#include "CudaOptimizer.h"

#include <cuda_runtime.h>
#include <cufft.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

constexpr unsigned int kThreads = 256;
constexpr double kEnergyEpsilon = 1e-18;

struct ReductionSums {
	double targetSignal;
	double reconstructedAll;
	double reconstructedSignal;
};

struct UpdateScales {
	double gsScale;
	double mrafTargetScale;
	double mrafReconstructedScale;
};

void throwCudaError(cudaError_t status, const char* operation) {
	if (status != cudaSuccess) {
		std::ostringstream message;
		message << operation << ": " << cudaGetErrorString(status);
		throw std::runtime_error(message.str());
	}
}

void throwCufftError(cufftResult status, const char* operation) {
	if (status != CUFFT_SUCCESS) {
		std::ostringstream message;
		message << operation << " failed with cuFFT status " << static_cast<int>(status);
		throw std::runtime_error(message.str());
	}
}

class DeviceBuffer {
public:
	explicit DeviceBuffer(std::size_t bytes) {
		throwCudaError(cudaMalloc(reinterpret_cast<void**>(&pointer_), bytes), "cudaMalloc");
	}

	~DeviceBuffer() {
		if (pointer_ != nullptr) {
			cudaFree(pointer_);
		}
	}

	DeviceBuffer(const DeviceBuffer&) = delete;
	DeviceBuffer& operator=(const DeviceBuffer&) = delete;

	void* get() const { return pointer_; }

private:
	void* pointer_ = nullptr;
};

class FftPlan {
public:
	FftPlan(int width, int height) {
		throwCufftError(cufftPlan2d(&plan_, height, width, CUFFT_Z2Z), "cufftPlan2d");
	}

	~FftPlan() {
		if (plan_ != 0) {
			cufftDestroy(plan_);
		}
	}

	FftPlan(const FftPlan&) = delete;
	FftPlan& operator=(const FftPlan&) = delete;

	cufftHandle get() const { return plan_; }

private:
	cufftHandle plan_ = 0;
};

__device__ double positiveAngle(double y, double x) {
	double angle = atan2(y, x);
	return angle < 0.0 ? angle + 6.283185307179586476925286766559 : angle;
}

__global__ void makeComplexField(
	const double* magnitude,
	const double* phase,
	cufftDoubleComplex* field,
	std::size_t count) {
	const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < count) {
		const double mag = magnitude[i];
		const double angle = phase[i];
		field[i].x = mag * cos(angle);
		field[i].y = mag * sin(angle);
	}
}

__global__ void constrainSpectrum(
	const cufftDoubleComplex* spectrum,
	cufftDoubleComplex* constrained,
	double* forwardPhase,
	std::size_t count) {
	const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < count) {
		const double angle = positiveAngle(spectrum[i].y, spectrum[i].x);
		forwardPhase[i] = angle;
		constrained[i].x = cos(angle);
		constrained[i].y = sin(angle);
	}
}

__global__ void extractReconstruction(
	const cufftDoubleComplex* reconstruction,
	double* magnitude,
	double* phase,
	double inverseScale,
	std::size_t count) {
	const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i < count) {
		const double real = reconstruction[i].x * inverseScale;
		const double imag = reconstruction[i].y * inverseScale;
		magnitude[i] = hypot(real, imag);
		phase[i] = positiveAngle(imag, real);
	}
}
__global__ void reduceEnergies(
	const double* target,
	const double* reconstructed,
	int width,
	int signalRows,
	std::size_t count,
	ReductionSums* partials) {
	__shared__ double targetSums[kThreads];
	__shared__ double reconstructedAllSums[kThreads];
	__shared__ double reconstructedSignalSums[kThreads];

	const unsigned int lane = threadIdx.x;
	const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + lane;
	double targetSignal = 0.0;
	double reconstructedAll = 0.0;
	double reconstructedSignal = 0.0;

	if (i < count) {
		const double rec = reconstructed[i];
		reconstructedAll = rec * rec;
		const std::size_t y = i / static_cast<std::size_t>(width);
		if (y < static_cast<std::size_t>(signalRows)) {
			const double amplitude = target[i];
			targetSignal = amplitude * amplitude;
			reconstructedSignal = reconstructedAll;
		}
	}

	targetSums[lane] = targetSignal;
	reconstructedAllSums[lane] = reconstructedAll;
	reconstructedSignalSums[lane] = reconstructedSignal;
	__syncthreads();

	for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
		if (lane < stride) {
			targetSums[lane] += targetSums[lane + stride];
			reconstructedAllSums[lane] += reconstructedAllSums[lane + stride];
			reconstructedSignalSums[lane] += reconstructedSignalSums[lane + stride];
		}
		__syncthreads();
	}

	if (lane == 0) {
		partials[blockIdx.x].targetSignal = targetSums[0];
		partials[blockIdx.x].reconstructedAll = reconstructedAllSums[0];
		partials[blockIdx.x].reconstructedSignal = reconstructedSignalSums[0];
	}
}

__global__ void finalizeEnergies(
	const ReductionSums* partials,
	std::size_t partialCount,
	UpdateScales* scales) {
	if (blockIdx.x == 0 && threadIdx.x == 0) {
		double targetSignal = 0.0;
		double reconstructedAll = 0.0;
		double reconstructedSignal = 0.0;
		for (std::size_t i = 0; i < partialCount; ++i) {
			targetSignal += partials[i].targetSignal;
			reconstructedAll += partials[i].reconstructedAll;
			reconstructedSignal += partials[i].reconstructedSignal;
		}
		scales->gsScale = reconstructedSignal > kEnergyEpsilon
			? sqrt(targetSignal / reconstructedSignal)
			: 1.0;
		scales->mrafTargetScale = targetSignal > kEnergyEpsilon
			? 1.0 / sqrt(targetSignal)
			: 0.0;
		scales->mrafReconstructedScale = reconstructedAll > kEnergyEpsilon
			? 1.0 / sqrt(reconstructedAll)
			: 0.0;
	}
}

__global__ void updateMagnitude(
	const double* target,
	const double* reconstructed,
	double* currentMagnitude,
	const UpdateScales* scales,
	std::size_t count,
	int width,
	int signalRows,
	int method,
	double beta,
	double mrafM) {
	const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (i >= count) {
		return;
	}

	if (method == static_cast<int>(CudaMethod::FullGs)) {
		currentMagnitude[i] = target[i];
		return;
	}

	const std::size_t y = i / static_cast<std::size_t>(width);
	if (method == static_cast<int>(CudaMethod::Mraf)) {
		if (y < static_cast<std::size_t>(signalRows)) {
			currentMagnitude[i] = mrafM * target[i] * scales->mrafTargetScale;
		} else {
			currentMagnitude[i] = (1.0 - mrafM) * reconstructed[i] * scales->mrafReconstructedScale;
		}
		return;
	}

	if (y < static_cast<std::size_t>(signalRows)) {
		const double relaxed = (1.0 - beta) * (reconstructed[i] * scales->gsScale)
			+ beta * target[i];
		currentMagnitude[i] = relaxed > 0.0 ? relaxed : 0.0;
	} else {
		currentMagnitude[i] = reconstructed[i] * scales->gsScale;
	}
}

void checkLaunch(const char* operation) {
	throwCudaError(cudaGetLastError(), operation);
}

} // namespace

bool cudaCheckDevice(std::string& error) {
	error.clear();
	int deviceCount = 0;
	cudaError_t status = cudaGetDeviceCount(&deviceCount);
	if (status != cudaSuccess) {
		error = std::string("CUDA device query failed: ") + cudaGetErrorString(status);
		return false;
	}
	if (deviceCount <= 0) {
		error = "No CUDA-capable device is available.";
		return false;
	}

	int currentDevice = 0;
	status = cudaGetDevice(&currentDevice);
	if (status != cudaSuccess) {
		error = std::string("CUDA current-device query failed: ") + cudaGetErrorString(status);
		return false;
	}
	cudaDeviceProp properties{};
	status = cudaGetDeviceProperties(&properties, currentDevice);
	if (status != cudaSuccess) {
		error = std::string("CUDA device properties query failed: ") + cudaGetErrorString(status);
		return false;
	}
	if (properties.major == 0) {
		error = "The selected CUDA device does not support CUDA compute kernels.";
		return false;
	}
	return true;
}

bool cudaOptimize(
	const double* target,
	const double* initialPhase,
	double* outputPhase,
	int width,
	int height,
	int signalRows,
	int iterations,
	CudaMethod method,
	double beta,
	double mrafM,
	std::string& error) {
	error.clear();
	try {
		if (target == nullptr || initialPhase == nullptr || outputPhase == nullptr) {
			throw std::invalid_argument("target, initialPhase, and outputPhase must be non-null.");
		}
		if (width <= 0 || height <= 0) {
			throw std::invalid_argument("width and height must be positive.");
		}
		if (signalRows < 0 || signalRows > height) {
			throw std::invalid_argument("signalRows must be between zero and height.");
		}
		if (iterations <= 0) {
			throw std::invalid_argument("iterations must be positive.");
		}
		if (method != CudaMethod::GsBeta && method != CudaMethod::Mraf && method != CudaMethod::FullGs) {
			throw std::invalid_argument("method is not a supported CudaMethod value.");
		}
		if (!std::isfinite(beta) || !std::isfinite(mrafM)) {
			throw std::invalid_argument("beta and mrafM must be finite.");
		}

		const std::size_t cols = static_cast<std::size_t>(width);
		const std::size_t rows = static_cast<std::size_t>(height);
		if (rows > std::numeric_limits<std::size_t>::max() / cols) {
			throw std::invalid_argument("image dimensions overflow the address space.");
		}
		const std::size_t count = cols * rows;
		if (count > std::numeric_limits<std::size_t>::max() / sizeof(cufftDoubleComplex)) {
			throw std::invalid_argument("image buffers exceed the address space.");
		}
		const std::size_t scalarBytes = count * sizeof(double);
		const std::size_t complexBytes = count * sizeof(cufftDoubleComplex);
		const std::size_t blockCountSize = (count + kThreads - 1) / kThreads;
		if (blockCountSize > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
			throw std::invalid_argument("image is too large for CUDA's one-dimensional launch grid.");
		}
		const unsigned int blockCount = static_cast<unsigned int>(blockCountSize);

		for (std::size_t i = 0; i < count; ++i) {
			if (!std::isfinite(target[i]) || target[i] < 0.0) {
				throw std::invalid_argument("target amplitudes must be finite and nonnegative.");
			}
			if (!std::isfinite(initialPhase[i])) {
				throw std::invalid_argument("initialPhase values must be finite.");
			}
		}

		throwCudaError(cudaGetLastError(), "checking prior CUDA runtime status");
		DeviceBuffer targetDevice(scalarBytes);
		DeviceBuffer currentMagnitude(scalarBytes);
		DeviceBuffer currentPhase(scalarBytes);
		DeviceBuffer reconstructedMagnitude(scalarBytes);
		DeviceBuffer forwardPhase(scalarBytes);
		DeviceBuffer fieldDevice(complexBytes);
		DeviceBuffer spectrumDevice(complexBytes);
		DeviceBuffer constrainedDevice(complexBytes);
		DeviceBuffer reconstructionDevice(complexBytes);
		DeviceBuffer scalesDevice(sizeof(UpdateScales));
		DeviceBuffer partialsDevice(blockCountSize * sizeof(ReductionSums));
		FftPlan plan(width, height);

		throwCudaError(cudaMemcpy(targetDevice.get(), target, scalarBytes, cudaMemcpyHostToDevice), "copying target amplitudes to CUDA device");
		throwCudaError(cudaMemcpy(currentMagnitude.get(), target, scalarBytes, cudaMemcpyHostToDevice), "initializing CUDA amplitude buffer");
		throwCudaError(cudaMemcpy(currentPhase.get(), initialPhase, scalarBytes, cudaMemcpyHostToDevice), "copying initial phase to CUDA device");

		const dim3 grid(blockCount);
		const dim3 block(kThreads);
		const double inverseScale = 1.0 / static_cast<double>(count);
		for (int iteration = 0; iteration < iterations; ++iteration) {
			makeComplexField<<<grid, block>>>(
				static_cast<const double*>(currentMagnitude.get()),
				static_cast<const double*>(currentPhase.get()),
				static_cast<cufftDoubleComplex*>(fieldDevice.get()),
				count);
			checkLaunch("makeComplexField kernel");

			throwCufftError(cufftExecZ2Z(
				plan.get(),
				static_cast<cufftDoubleComplex*>(fieldDevice.get()),
				static_cast<cufftDoubleComplex*>(spectrumDevice.get()),
				CUFFT_FORWARD), "forward cuFFT");

			constrainSpectrum<<<grid, block>>>(
				static_cast<const cufftDoubleComplex*>(spectrumDevice.get()),
				static_cast<cufftDoubleComplex*>(constrainedDevice.get()),
				static_cast<double*>(forwardPhase.get()),
				count);
			checkLaunch("constrainSpectrum kernel");

			throwCufftError(cufftExecZ2Z(
				plan.get(),
				static_cast<cufftDoubleComplex*>(constrainedDevice.get()),
				static_cast<cufftDoubleComplex*>(reconstructionDevice.get()),
				CUFFT_INVERSE), "inverse cuFFT");

			extractReconstruction<<<grid, block>>>(
				static_cast<const cufftDoubleComplex*>(reconstructionDevice.get()),
				static_cast<double*>(reconstructedMagnitude.get()),
				static_cast<double*>(currentPhase.get()),
				inverseScale,
				count);
			checkLaunch("extractReconstruction kernel");

			if (method != CudaMethod::FullGs) {
				reduceEnergies<<<grid, block>>>(
					static_cast<const double*>(targetDevice.get()),
					static_cast<const double*>(reconstructedMagnitude.get()),
					width,
					signalRows,
					count,
					static_cast<ReductionSums*>(partialsDevice.get()));
				checkLaunch("reduceEnergies kernel");

				finalizeEnergies<<<1, 1>>>(
					static_cast<const ReductionSums*>(partialsDevice.get()),
					blockCountSize,
					static_cast<UpdateScales*>(scalesDevice.get()));
				checkLaunch("finalizeEnergies kernel");
			}

			updateMagnitude<<<grid, block>>>(
				static_cast<const double*>(targetDevice.get()),
				static_cast<const double*>(reconstructedMagnitude.get()),
				static_cast<double*>(currentMagnitude.get()),
				static_cast<const UpdateScales*>(scalesDevice.get()),
				count,
				width,
				signalRows,
				static_cast<int>(method),
				beta,
				mrafM);
			checkLaunch("updateMagnitude kernel");
		}

		throwCudaError(cudaMemcpy(outputPhase, forwardPhase.get(), scalarBytes, cudaMemcpyDeviceToHost), "copying final GS phase to host");
		return true;
	} catch (const std::exception& exception) {
		error = exception.what();
		return false;
	}
}

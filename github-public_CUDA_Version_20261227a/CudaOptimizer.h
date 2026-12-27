#pragma once

#include <string>

enum class CudaMethod {
	GsBeta,
	Mraf,
	FullGs
};

bool cudaCheckDevice(std::string& error);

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
	std::string& error);

// Copyright (C) 1991-93 2004-26 by SIT & Koki Sato, Masataka Totsuka, Kenji Kiuchi
//
// CGH_FFT.cpp file (C++ version)
// * This program is intended exclusively for x64 (64-bit CPU spec).
//
// CV_PI;// 6.28318530717958647692  //Created 2*pi using CV_PI*2.0.
// 
// Create it as a console application.
// * Please use the OpenCV 4.140 series and Microsoft Visual Studio 2026.

#include <omp.h>

#define _CRT_SECURE_NO_WARNINGS
#include <cmath>
#include <time.h>     // for clock()

#include <iostream>
#include <iomanip>

#include <fstream>
#include <string>
#include <sstream>

#include <vector>
#include <filesystem>
#include <mutex>

#include <algorithm>
#include <windows.h>
#include <stdlib.h>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#ifdef CGH_ENABLE_CUDA
#include "CudaOptimizer.h"
#endif
#pragma comment (lib, "winmm.lib") 

#define M_MAT 256
#define H_MAT 128

constexpr int IMAGE_WIDTH = 192;
constexpr int IMAGE_HEIGHT = 192;
constexpr int FFT_WIDTH = IMAGE_WIDTH;
constexpr int FFT_HEIGHT = 2 * IMAGE_HEIGHT;

#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

using namespace cv;
using namespace std;

//0: Enable the evaluation command.
//1: Disable the evaluation command.
#define MODE_CUT 0
//0: Enable the display command.
//1: Disable the display command.
#define DISP_CUT 1

// Amplitude-constraint relaxation parameter beta for the GS method (GS-beta)
//   Signal region: |x| = max(0, (1-beta)*|U|*scale + beta*A)
//   1.0: standard GS (pure replacement), 2.05: recommended (diverges above approx. 2.08)
#define GS_BETA_VAL 2.05

#define NloopMIT 20//4000//Number of MIT processing loop iterations

constexpr int REFERENCE_IMAGE_COUNT = 13;
constexpr int REFERENCE_IMAGE_FIRST = 4000;

#define FIXED_INITIAL_PHASE_SEED 123456789ULL


// ==========================================================
// Common SSIM Computation Function
//
// Computes the Structural Similarity Index (SSIM) between two images (i1, i2).
// Constants C1 and C2 can be configured based on the evaluation criteria:
//   - Standard SSIM (8-bit [0, 255] scale, L=255, K1=0.01, K2=0.03):
//       C1 = (K1 * L)^2 = 6.5025,  C2 = (K2 * L)^2 = 58.5225
//   - Prof. Yoshikawa's criteria (Normalized [0, 1] scale):
//       C1 = 0.01,  C2 = 0.03
//
// @param i1, i2 Input images (CV_8U or CV_64F).
// @param C1, C2 Stabilization constants (default: Standard SSIM for 8-bit).
// @param depth  Internal computation precision (CV_32F or CV_64F).
// @return cv::Scalar Mean SSIM value across channels.
// ==========================================================
cv::Scalar computeSSIM(const cv::Mat& i1, const cv::Mat& i2,
	double C1 = 6.5025, double C2 = 58.5225, int depth = CV_64F)
{
	cv::Mat I1, I2;
	i1.convertTo(I1, depth);
	i2.convertTo(I2, depth);

	cv::Mat I2_2 = I2.mul(I2);
	cv::Mat I1_2 = I1.mul(I1);
	cv::Mat I1_I2 = I1.mul(I2);

	cv::Mat mu1, mu2;
	cv::GaussianBlur(I1, mu1, cv::Size(11, 11), 1.5);
	cv::GaussianBlur(I2, mu2, cv::Size(11, 11), 1.5);

	cv::Mat mu1_2 = mu1.mul(mu1);
	cv::Mat mu2_2 = mu2.mul(mu2);
	cv::Mat mu1_mu2 = mu1.mul(mu2);

	cv::Mat sigma1_2, sigma2_2, sigma12;
	cv::GaussianBlur(I1_2, sigma1_2, cv::Size(11, 11), 1.5);
	sigma1_2 -= mu1_2;

	cv::GaussianBlur(I2_2, sigma2_2, cv::Size(11, 11), 1.5);
	sigma2_2 -= mu2_2;

	cv::GaussianBlur(I1_I2, sigma12, cv::Size(11, 11), 1.5);
	sigma12 -= mu1_mu2;

	cv::Mat t1, t2, t3;
	t1 = 2 * mu1_mu2 + C1;
	t2 = 2 * sigma12 + C2;
	t3 = t1.mul(t2);

	t1 = mu1_2 + mu2_2 + C1;
	t2 = sigma1_2 + sigma2_2 + C2;
	t1 = t1.mul(t2);

	cv::Mat ssim_map;
	cv::divide(t3, t1, ssim_map);

	return cv::mean(ssim_map);
}

// ==========================================================
// Standard SSIM (for AI paper comparison: K1=0.01, K2=0.03, L=255)
// Arguments i1, i2 are expected to be 8-bit images (CV_8U, 0-255) or 64F images
// ==========================================================
double getStandardSSIM(const cv::Mat& i1, const cv::Mat& i2)
{
	return computeSSIM(i1, i2, 6.5025, 58.5225, CV_32F)[0];
}
// ==========================================================
// Prof. Yoshikawa's constant-based SSIM (for images normalized to 0-1: C1=0.01, C2=0.03)
// ==========================================================
cv::Scalar getSSIM(const cv::Mat& i1, const cv::Mat& i2) {
	return computeSSIM(i1, i2, 0.01, 0.03, CV_64F);
}

// Simplified HVS weight matrix (defined as an example)
cv::Mat generateHVSWeight(const cv::Size& blockSize) {
	static const double hvsWeightValues[8][8] = {
		{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5},
		{0.5, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.5},
		{0.5, 0.6, 0.7, 0.7, 0.7, 0.7, 0.6, 0.5},
		{0.5, 0.6, 0.7, 0.8, 0.8, 0.7, 0.6, 0.5},
		{0.5, 0.6, 0.7, 0.8, 0.8, 0.7, 0.6, 0.5},
		{0.5, 0.6, 0.7, 0.7, 0.7, 0.7, 0.6, 0.5},
		{0.5, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.5},
		{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}
	};

	CV_Assert(blockSize.width == 8 && blockSize.height == 8);
	cv::Mat weights(blockSize, CV_64F);
	for (int row = 0; row < blockSize.height; ++row) {
		for (int col = 0; col < blockSize.width; ++col) {
			weights.at<double>(row, col) = hvsWeightValues[row][col];
		}
	}
	return weights;
}

// Split the image into 8x8 blocks and apply DCT and weighting
cv::Mat applyDCTandWeight(const cv::Mat& image, const cv::Mat& weights) {
	cv::Mat processed = cv::Mat::zeros(image.size(), CV_64F);
	for (int i = 0; i < image.rows; i += 8) {
		for (int j = 0; j < image.cols; j += 8) {
			cv::Rect blockRect(j, i, 8, 8);
			cv::Mat block = image(blockRect);
			cv::Mat blockdouble;
			block.convertTo(blockdouble, CV_64F);

			// Apply DCT
			cv::Mat dctBlock;
			cv::dct(blockdouble, dctBlock);

			// Apply the weight matrix
			cv::Mat weightedBlock = dctBlock.mul(weights);

			// Save the result
			weightedBlock.copyTo(processed(blockRect));
		}
	}
	return processed;
}
// additional functions/////////////////////////////////////
void addNoiseSoltPepperMono(Mat& src, Mat& dest, double per)
{
	cv::RNG rng;
#pragma omp parallel for
	for (int j = 0; j < src.rows; j++)
	{
		uchar* s = src.ptr(j);
		uchar* d = dest.ptr(j);
		for (int i = 0; i < src.cols; i++)
		{
			double a1 = rng.uniform((double)0, (double)1);

			if (a1 > per)
				d[i] = s[i];
			else
			{
				double a2 = rng.uniform((double)0, (double)1);
				if (a2 > 0.5)d[i] = 0;
				else d[i] = 255;
			}
		}
	}
}
void addNoiseMono(Mat& src, Mat& dest, double sigma)
{
	Mat s;
	src.convertTo(s, CV_16S);
	Mat n(s.size(), CV_16S);
	randn(n, 0, sigma);
	Mat temp = s + n;
	temp.convertTo(dest, CV_8U);
}

double GetPSNR(const cv::Mat& I1, const cv::Mat& I2) {
	cv::Mat s1;
	absdiff(I1, I2, s1);       // |I1 - I2|
	s1.convertTo(s1, CV_64F);  // Convert to double
	s1 = s1.mul(s1);           // Square each element

	cv::Scalar s = sum(s1);    // Sum elements per channel

	double sse = s.val[0] + s.val[1] + s.val[2]; // Sum channels

	if (sse <= 1e-10) { // For small values return zero
		return 0;
	}
	else {
		double mse = sse / (double)(I1.channels() * I1.total());
		double psnr = 10.0 * log10((255.0 * 255.0) / mse);
		return psnr;
	}
}

double calcPSNR(Mat& src, Mat& dest)
{
	Mat ssrc;
	Mat ddest;
	if (src.channels() == 1)
	{
		src.convertTo(ssrc, CV_64F);
		dest.convertTo(ddest, CV_64F);
	}
	else
	{
		cvtColor(src, ssrc, cv::COLOR_BGR2YUV);
		cvtColor(dest, ddest, cv::COLOR_BGR2YUV);
	}
	double sn = GetPSNR(ssrc, ddest);
	return sn;
}

// Calculate PSNR-HVS
double calculatePSNRHVS(const cv::Mat& original, const cv::Mat& distorted, const cv::Mat& weights) {
	cv::Mat originalProcessed = applyDCTandWeight(original, weights);
	cv::Mat distortedProcessed = applyDCTandWeight(distorted, weights);

	// Compute mean squared error (MSE)
	cv::Mat diff = originalProcessed - distortedProcessed;
	cv::Mat squaredError;
	cv::multiply(diff, diff, squaredError);

	double mse = cv::mean(squaredError)[0];
	double maxPixel = 255.0;//the constant representing the maximum pixel value used in the numerator of the PSNR formula for 8‑bit images (0–255)

	// Calculate PSNR-HVS
	double psnrHVS = 10.0 * std::log10((maxPixel * maxPixel) / mse);
	return psnrHVS;
}

// Compute masking coefficients
cv::Mat calculateMasking(const cv::Mat& dctBlock) {
	cv::Mat masking = cv::abs(dctBlock); // Use the absolute value of the DCT coefficients
	return cv::min(masking, cv::Mat::ones(masking.size(), CV_64F) * 255); // Range limiting
}

// Split the image into 8x8 blocks and apply DCT, weighting, and masking
cv::Mat applyDCTWeightMasking(const cv::Mat& image, const cv::Mat& weights) {
	cv::Mat processed = cv::Mat::zeros(image.size(), CV_64F);

	for (int i = 0; i < image.rows; i += 8) {
		for (int j = 0; j < image.cols; j += 8) {
			cv::Rect blockRect(j, i, 8, 8);
			cv::Mat block = image(blockRect);
			cv::Mat blockdouble;
			block.convertTo(blockdouble, CV_64F);

			// Apply DCT
			cv::Mat dctBlock;
			cv::dct(blockdouble, dctBlock);

			// Apply HVS weights
			cv::Mat weightedBlock = dctBlock.mul(weights);

			// Apply masking
			cv::Mat masking = calculateMasking(dctBlock);
			cv::Mat maskedBlock = weightedBlock.mul(masking);

			// Save the result
			maskedBlock.copyTo(processed(blockRect));
		}
	}
	return processed;
}

// Calculate PSNR-HVS-M
double calculatePSNRHVSM(const cv::Mat& original, const cv::Mat& distorted, const cv::Mat& weights) {
	cv::Mat originalProcessed = applyDCTWeightMasking(original, weights);
	cv::Mat distortedProcessed = applyDCTWeightMasking(distorted, weights);

	// Compute mean squared error (MSE)
	cv::Mat diff = originalProcessed - distortedProcessed;
	cv::Mat squaredError;
	cv::multiply(diff, diff, squaredError);

	double mse = cv::mean(squaredError)[0];
	double maxPixel = 255.0;//the constant representing the maximum pixel value used in the numerator of the PSNR formula for 8‑bit images (0–255)

	// Calculate PSNR-HVS-M
	double psnrHVSM = 10.0 * std::log10((maxPixel * maxPixel) / mse);
	return psnrHVSM;
}
/**************************/
void sinF(const Mat& mat, Mat& sinMat) {
#pragma omp parallel for collapse(2)
	// Apply the sin function to each element
	for (int i = 0; i < mat.rows; ++i) {
		for (int j = 0; j < mat.cols; ++j) {
			sinMat.at<double>(i, j) = std::sinf(mat.at<double>(i, j));
		}
	}
}
void cosF(const Mat& mat, Mat& cosMat) {
#pragma omp parallel for collapse(2)
	// Apply the cos function to each element
	for (int i = 0; i < mat.rows; ++i) {
		for (int j = 0; j < mat.cols; ++j) {
			cosMat.at<double>(i, j) = std::cosf(mat.at<double>(i, j));
		}
	}
}
void writeMatToCSV(const Mat& mat, const string& filename) {
	ofstream file(filename);

	if (!file.is_open()) {
		cerr << "Error opening file: " << filename << endl;
		return;
	}

	for (int i = 0; i < mat.rows; ++i) {
	    for (int j = mat.cols - 1; j > 0 ; --j) {
		//for (int j = 0; j < mat.cols; ++j) {
			file << mat.at<double>(i, j);
			if (j > 0) {
			//if (j < mat.cols - 1) {
				file << ",";
			}
		}
		file << endl;
	}

	file.close();
}

static bool prepareInputImage(const cv::Mat& image, const std::string& filename, cv::Mat& padded)
{
	if (image.empty() || image.type() != CV_8UC1 || image.cols != IMAGE_WIDTH || image.rows != IMAGE_HEIGHT) {
		std::cerr << "Expected a 192x192 grayscale image: " << filename << std::endl;
		return false;
	}
	cv::Mat framed;
	cv::copyMakeBorder(image(cv::Rect(1, 1, IMAGE_WIDTH - 2, IMAGE_HEIGHT - 2)),
		framed, 1, 1, 1, 1, cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar(255));
	padded = cv::Mat::zeros(FFT_HEIGHT, FFT_WIDTH, CV_8U);
	framed.copyTo(padded(cv::Rect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT)));
	return true;
}

string Img_Read(string FILE_DTOP, int NsLoop, Mat& grayImage)
{
	const std::string filename = FILE_DTOP + "192DATA\\" + std::to_string(REFERENCE_IMAGE_FIRST + NsLoop) + ".png";
	std::ifstream ifs(filename, std::ios::binary);
	if (!ifs) {
		std::cerr << "Error: The file could not be opened. (" << filename << ")" << std::endl;
		return "";
	}
	std::vector<char> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
	const cv::Mat image = cv::imdecode(buf, IMREAD_GRAYSCALE);
	if (!prepareInputImage(image, filename, grayImage)) return "";
	return filename;
}
void Img_FFT(const int NbannMe, Mat& WkQ, Mat& re, Mat& im,
	Mat& complexImage, Mat* planes,
	Mat& Trans, int curSize)
{
	Mat WkP(curSize, curSize, CV_64F);
	Mat WkR(curSize, curSize, CV_64F);

	cosF(Trans, WkP);
	planes[0] = WkQ.mul(WkP);//Tabulated the random sine/cosine.//b[i][MAX_MAT - 1 - j]*exp(0.0)*cos(Trans[i][j]);
	sinF(Trans, WkR);
	planes[1] = WkQ.mul(WkR);//Tabulated the random sine/cosine.//b[i][MAX_MAT - 1 - j]*exp(0.0)*sin(Trans[i][j]);

	cv::merge(planes, 2, complexImage);
	cv::dft(complexImage, complexImage);
	cv::split(complexImage, planes);

	re = planes[0];// Assign the real part
	im = planes[1];// Assign the imaginary part
}

// Function to change the console text color
void SetConsoleColor(WORD color) {
	HANDLE hConsole = GetStdHandle(STD_OUTPUT_HANDLE);
	SetConsoleTextAttribute(hConsole, color);
}
// Function to get the computer name
std::string getComputerName() {
	char name[256];
	DWORD size = sizeof(name);
	//if (GetComputerNameW(name, &size)) {// For Unicode version
	if (GetComputerNameA(name, &size)) {// For ANSI version
		return std::string(name);
	}
	return "Unknown";
}

// 2D Otsu method core: finds the optimal (s,t) using jointHist.
// Return value: bestBetween (the maximum between-class variance)
// best_s, best_t hold the respective thresholds
static double compute2DOtsuFromJoint(const cv::Mat& jointHist, int& best_s, int& best_t)
{
	// jointHist: CV_64F 256x256 (raw counts)
	const int L = 256;
	double total = cv::sum(jointHist)[0];
	if (total <= 0.0) { best_s = best_t = 0; return 0.0; }

	// Normalized probability p(i,j)
	cv::Mat P(L, L, CV_64F);
	P = jointHist / total;

	// Build cumulative sums (size = (L+1)x(L+1)): S, SX, SY
	std::vector<std::vector<double>> S(L + 1, std::vector<double>(L + 1, 0.0));
	std::vector<std::vector<double>> SX(L + 1, std::vector<double>(L + 1, 0.0));
	std::vector<std::vector<double>> SY(L + 1, std::vector<double>(L + 1, 0.0));

	for (int i = 0; i < L; ++i) {
		double rowSumS = 0.0, rowSumSX = 0.0, rowSumSY = 0.0;
		for (int j = 0; j < L; ++j) {
			double pij = P.at<double>(i, j);
			rowSumS += pij;
			rowSumSX += pij * static_cast<double>(i);
			rowSumSY += pij * static_cast<double>(j);
			S[i + 1][j + 1] = S[i][j + 1] + rowSumS;
			SX[i + 1][j + 1] = SX[i][j + 1] + rowSumSX;
			SY[i + 1][j + 1] = SY[i][j + 1] + rowSumSY;
		}
	}

	// Overall first-order moment
	double SX_total = SX[L][L];
	double SY_total = SY[L][L];

	// Evaluate (s,t) by full search
	double bestBetween = -1.0;
	best_s = best_t = 0;
	for (int s = 0; s < L; ++s) {
		for (int t = 0; t < L; ++t) {
			// C0: i <= s, j <= t  -> access cumulative at (s+1,t+1)
			double w0 = S[s + 1][t + 1];
			if (w0 <= 0.0 || w0 >= 1.0) continue;
			double sx0 = SX[s + 1][t + 1];
			double sy0 = SY[s + 1][t + 1];
			double mu0x = sx0 / w0;
			double mu0y = sy0 / w0;

			double w1 = 1.0 - w0;
			double sx1 = SX_total - sx0;
			double sy1 = SY_total - sy0;
			double mu1x = sx1 / w1;
			double mu1y = sy1 / w1;

			double dx = mu0x - mu1x;
			double dy = mu0y - mu1y;
			double between = w0 * w1 * (dx * dx + dy * dy);

			if (between > bestBetween) {
				bestBetween = between;
				best_s = s;
				best_t = t;
			}
		}
	}
	return bestBetween;
}
// approx2D Otsu (approximate 2D Otsu method using only Srv_hist)
// Description:
//   The input is only Srv_hist (1D histogram, 256 bins); without using image data, this computes
//   approximate 2D Otsu thresholds (s,t). Internally, assuming that for intensity i the local
//   average j is distributed around i, a pseudo 256x256 joint-histogram is created via Gaussian
//   smoothing, and (s,t) is searched for using the existing compute2DOtsuFromJoint. Finally, the
//   "white ratio" and "black ratio" are also returned.
//
// Arguments:
//   - const cv::Mat& Srv_hist
//       1D histogram (CV_64F of length 256, or a 1x256 / 256x1 row/column vector)
//   - int& out_s
//       Output: threshold s on the intensity side (0..255)
//   - int& out_t
//       Output: threshold t on the local-average side (0..255)
//   - double& whiteRatioPercent
//       Output: percentage (%) of pixels classified as "white"
//   - double& blackRatioPercent
//       Output: percentage (%) of pixels classified as "black"
//   - double sigma = 5.0
//       Optional: Gaussian width (standard deviation) used to build the pseudo joint-histogram.
//       Smaller values give a sharper distribution close to mean=j.
// Return value:
//   None (output is set via reference arguments out_s, out_t, whiteRatioPercent, blackRatioPercent)
//
// Notes:
//   - If the histogram contains all zeros, out_s=out_t=0, whiteRatio=0, blackRatio=100 are returned.
//   - This method is an "approximation". Results may differ from the true 2D Otsu (using the image's
//     actual joint-histogram).
//   - Uses compute2DOtsuFromJoint (an existing function in this file).
static void approx2DOtsuFromSrvHist_only(
	const cv::Mat& Srv_hist,
	int& out_s,
	int& out_t,
	double& whiteRatioPercent,
	double& blackRatioPercent,
	double sigma = 5.0)
{
	// Initialization
	out_s = 0; out_t = 0;
	whiteRatioPercent = 0.0; blackRatioPercent = 100.0;

	if (Srv_hist.empty()) return;

	// Convert the histogram to a CV_64F vector (shape: 256 elements)
	cv::Mat hist64;
	if (Srv_hist.type() == CV_64F) {
		hist64 = Srv_hist.clone();
	}
	else {
		Srv_hist.convertTo(hist64, CV_64F);
	}

	// Shape check: convert 1x256 or 256x1 into a 256-length vector
	cv::Mat histVec;
	if (hist64.rows == 1 && hist64.cols == 256) histVec = hist64.reshape(1, 256);
	else if (hist64.rows == 256 && hist64.cols == 1) histVec = hist64;
	else if (hist64.total() == 256) histVec = hist64.reshape(1, 256);
	else {
		// Unexpected shape
		return;
	}

	// Get the total
	double totalCount = cv::sum(histVec)[0];
	if (totalCount <= 0.0) {
		// All zero
		out_s = out_t = 0;
		whiteRatioPercent = 0.0;
		blackRatioPercent = 100.0;
		return;
	}

	// Create a pseudo joint-histogram (256 x 256)
	cv::Mat jointHist = cv::Mat::zeros(256, 256, CV_64F);

	// Build a Gaussian kernel (only central differences are used, so compute the j weights for each center i)
	const double twoSigma2 = 2.0 * sigma * sigma;
	for (int i = 0; i < 256; ++i) {
		double hi = histVec.at<double>(i, 0);
		if (hi <= 0.0) continue;
		// Weight along the j axis (0..255)
		double sumW = 0.0;
		double wbuf[256];
		for (int j = 0; j < 256; ++j) {
			double d = static_cast<double>(j - i);
			double w = std::exp(-(d * d) / twoSigma2);
			wbuf[j] = w;
			sumW += w;
		}
		// Normalize and add to jointHist
		if (sumW <= 0.0) continue;
		double factor = hi / sumW;
		for (int j = 0; j < 256; ++j) {
			jointHist.at<double>(i, j) += factor * wbuf[j];
		}
	}

	// jointHist is built; use the existing compute2DOtsuFromJoint to find (s,t)
	int best_s = 0, best_t = 0;
	compute2DOtsuFromJoint(jointHist, best_s, best_t);

	// Let C0 be (i <= s && j <= t) and C1 its complement
	double total = cv::sum(jointHist)[0];
	if (total <= 0.0) {
		out_s = best_s; out_t = best_t;
		whiteRatioPercent = 0.0; blackRatioPercent = 100.0;
		return;
	}

	double cntC0 = 0.0, cntC1 = 0.0;
	double sumI_C0 = 0.0, sumI_C1 = 0.0; // Sum of intensity for each class (weighted)
	for (int i = 0; i < 256; ++i) {
		for (int j = 0; j < 256; ++j) {
			double v = jointHist.at<double>(i, j);
			if (i <= best_s && j <= best_t) {
				cntC0 += v;
				sumI_C0 += v * static_cast<double>(i);
			}
			else {
				cntC1 += v;
				sumI_C1 += v * static_cast<double>(i);
			}
		}
	}

	// Mean intensity of each class
	double meanC0 = (cntC0 > 0.0) ? (sumI_C0 / cntC0) : 0.0;
	double meanC1 = (cntC1 > 0.0) ? (sumI_C1 / cntC1) : 0.0;

	// White is the class with the higher mean intensity
	double whiteCount = 0.0;
	if (meanC1 >= meanC0) whiteCount = cntC1;
	else whiteCount = cntC0;

	whiteRatioPercent = 100.0 * (whiteCount / total);
	blackRatioPercent = 100.0 - whiteRatioPercent;

	// Output
	out_s = best_s;
	out_t = best_t;
}



// --- Replace the 2D Otsu part inside drawHistogram with true 2D Otsu ---
// (Replace the section that builds meanImg inside the existing drawHistogram function with this implementation)
int drawHistogram(const cv::Mat& Mst_hist, const cv::Mat& Srv_hist, cv::Mat& histImage, int& Deff_median_OUT, Mat& img_Mst, Mat& img_Srv)
{
	int histSize = 256;
	int hist_w = 768; // Histogram width
	int hist_h = 250; // Histogram base height
	int scale_bar_height = 12;
	int label_height = 40;
	int text_height = 150; // Extended for displaying evaluation metrics

	int total_height = hist_h + scale_bar_height + label_height + text_height;

	// Set background color to white
	histImage = cv::Mat(total_height, hist_w, CV_8UC3, cv::Scalar(255, 255, 255));
	// Normalization (scale the vertical axis based on a fixed value)
	//cv::Mat normMstHist, normSrvHist;
	//cv::normalize(Mst_hist, normMstHist, 0, hist_h, cv::NORM_MINMAX);
	//cv::normalize(Srv_hist, normSrvHist, 0, hist_h, cv::NORM_MINMAX);


	// Draw the two histograms on the same vertical scale (scaled by the common max)
	const double mstMaxCount = cv::norm(Mst_hist, cv::NORM_INF); // max value
	const double srvMaxCount = cv::norm(Srv_hist, cv::NORM_INF); // max value
	const double maxCount = std::max(mstMaxCount, srvMaxCount);

	cv::Mat normMstHist, normSrvHist;
	if (maxCount > 0.0) {
		const double scale = static_cast<double>(hist_h) / maxCount;
		Mst_hist.convertTo(normMstHist, CV_32F, scale);
		Srv_hist.convertTo(normSrvHist, CV_32F, scale);
	}
	else {
		normMstHist = cv::Mat::zeros(Mst_hist.size(), CV_32F);
		normSrvHist = cv::Mat::zeros(Srv_hist.size(), CV_32F);
	}
	
	int bin_w = cvRound((double)hist_w / histSize);

	// Draw Srv_hist in black (originally white)
	for (int i = 1; i < histSize; i++) {
		cv::line(histImage,
			cv::Point(bin_w * (i - 1), hist_h - cvRound(normSrvHist.at<float>(i - 1))),
			cv::Point(bin_w * i, hist_h - cvRound(normSrvHist.at<float>(i))),
			cv::Scalar(0, 0, 0), 2, 8, 0); // Black
	}

	// Draw Mst_hist in red (unchanged)
	for (int i = 1; i < histSize; i++) {
		cv::line(histImage,
			cv::Point(bin_w * (i - 1), hist_h - cvRound(normMstHist.at<float>(i - 1))),
			cv::Point(bin_w * i, hist_h - cvRound(normMstHist.at<float>(i))),
			cv::Scalar(0, 0, 255), 2, 8, 0); // Red
	}

	// Draw grayscale bar (unchanged)
	for (int i = 0; i < hist_w; i++) {
		int v = cvRound((double)i / hist_w * 255.0);
		cv::line(histImage,
			cv::Point(i, hist_h),
			cv::Point(i, hist_h + scale_bar_height - 1),
			cv::Scalar(v, v, v), 1);
	}

	// Tick marks and labels (color set to black)
	int scale_y = hist_h + scale_bar_height;
	for (int i = 0; i <= histSize; i += 10) {
		int x = bin_w * i;
		cv::line(histImage, cv::Point(x, hist_h + scale_bar_height), cv::Point(x, scale_y + 6), cv::Scalar(0, 0, 0), 1);
		if (i == 0 || i == 128 || i == 255) {
			cv::putText(histImage, std::to_string(i), cv::Point(x - 12, scale_y + 24),
				cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2);
		}
	}

	// Axis label (color set to black)
	cv::putText(histImage, "Intensity (Grayscale 0-255)", cv::Point(425, total_height - text_height - 25),
		cv::FONT_HERSHEY_SIMPLEX, 0.73, cv::Scalar(0, 0, 0), 2);

	// --- Compute image entropy ---
	auto calcEntropy = [](const cv::Mat& img) -> double {
		cv::Mat hist;
		int histSize = 256;
		float range[] = { 0, 256 };
		const float* histRange = { range };
		cv::calcHist(&img, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange, true, false);
		double total = cv::sum(hist)[0];
		if (total <= 0.0) return 0.0;
		double entropy = 0.0;
		for (int i = 0; i < histSize; ++i) {
			double p = hist.at<float>(i) / total;
			if (p > 0.0) entropy -= p * std::log2(p);
		}
		return entropy;
		};

	// --- Compute spatial frequency ---
	auto calcSpatialFrequency = [](const cv::Mat& img) -> double {
		cv::Mat imgF;
		img.convertTo(imgF, CV_64F);
		double rf = 0.0, cf = 0.0;
		for (int y = 0; y < imgF.rows; ++y) {
			for (int x = 1; x < imgF.cols; ++x) {
				double diff = imgF.at<double>(y, x) - imgF.at<double>(y, x - 1);
				rf += diff * diff;
			}
		}
		rf = std::sqrt(rf / (imgF.rows * imgF.cols));
		for (int y = 1; y < imgF.rows; ++y) {
			for (int x = 0; x < imgF.cols; ++x) {
				double diff = imgF.at<double>(y, x) - imgF.at<double>(y - 1, x);
				cf += diff * diff;
			}
		}
		cf = std::sqrt(cf / (imgF.rows * imgF.cols));
		return std::sqrt(rf * rf + cf * cf);
		};

	// --- Compute entropy and spatial frequency from the original images ---
	double entropy_Mst = 0.0, entropy_Srv = 0.0, sf_Mst = 0.0, sf_Srv = 0.0;
	if (!img_Mst.empty()) {
		entropy_Mst = calcEntropy(img_Mst);
		sf_Mst = calcSpatialFrequency(img_Mst);
	}
	if (!img_Srv.empty()) {
		entropy_Srv = calcEntropy(img_Srv);
		sf_Srv = calcSpatialFrequency(img_Srv);
	}

	// --- Draw numeric values below the histogram ---
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(3);

	int out_s = 0, out_t = 0;
	double whiteRatioPercent;
	double blackRatioPercent;

	approx2DOtsuFromSrvHist_only(Srv_hist, out_s, out_t, whiteRatioPercent, blackRatioPercent, 5.0);
	// Display (2D Otsu)
	std::ostringstream otsuStream, otsuPercStream;
	otsuStream << "Otsu2D(approx) s=" << out_s << " t=" << out_t;
	otsuPercStream << " W:" << std::fixed << std::setprecision(2) << whiteRatioPercent << "% B:" << blackRatioPercent << "%";
	cv::putText(histImage, otsuStream.str() + otsuPercStream.str(), cv::Point(10, total_height - text_height + 25 * 0),
		cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(255, 0, 0), 2);

	// --- Continued: draw mean, median, and standard deviation (reuse the original code as-is) ---
	auto calculateStats = [](const cv::Mat& hist) {
		double mean = 0.0, stddev = 0.0, total = 0.0;
		for (int i = 0; i < hist.rows; i++) {
			double value = hist.at<float>(i);
			mean += i * value;
			total += value;
		}
		if (total == 0.0) return std::make_pair(0.0, 0.0);
		mean /= total;

		for (int i = 0; i < hist.rows; i++) {
			double value = hist.at<float>(i);
			stddev += (i - mean) * (i - mean) * value;
		}
		stddev = std::sqrt(stddev / total);
		return std::make_pair(mean, stddev);
		};

	auto calculateMedian = [](const cv::Mat& hist) {
		double total = 0.0;
		for (int i = 0; i < hist.rows; ++i) total += hist.at<float>(i);
		if (total <= 0.0) return 0.0;
		double half = total * 0.5;
		double cum = 0.0;
		for (int i = 0; i < hist.rows; ++i) {
			cum += hist.at<float>(i);
			if (cum >= half) return static_cast<double>(i);
		}
		return static_cast<double>(hist.rows - 1);
		};

	auto [Mst_mean, Mst_stddev] = calculateStats(Mst_hist);
	auto [Srv_mean, Srv_stddev] = calculateStats(Srv_hist);
	double Mst_median = calculateMedian(Mst_hist);
	double Srv_median = calculateMedian(Srv_hist);

	// Deff statistics
	double Deff_mean = 0.0, Deff_std = 0.0, Deff_median = 0.0;
	Deff_mean = (Srv_mean - Mst_mean);
	Deff_std = (Srv_stddev - Mst_stddev);
	Deff_median = (Srv_median - Mst_median);

	std::ostringstream SrvMeanStream, SrvMedianStream, SrvStddevStream;
	SrvMeanStream << std::fixed << std::setprecision(1) << Srv_mean;
	if (Srv_median <= 100)
	{
		SrvMedianStream << std::fixed << std::setprecision(1) << Srv_median;
	}
	else
	{
		SrvMedianStream << std::fixed << std::setprecision(1) << Srv_median;
	}
	SrvStddevStream << std::fixed << std::setprecision(1) << Srv_stddev;
	double fontsize = 1.1, linewith = 32;
	oss.str(""); oss.clear();
	oss << "Mean.:  " << SrvMeanStream.str();
	cv::putText(histImage, oss.str(), cv::Point(10, total_height - text_height + linewith * 2),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 0), 2);
	oss.str(""); oss.clear();
	oss << "Median: " << SrvMedianStream.str();
	cv::putText(histImage, oss.str(), cv::Point(10, total_height - text_height + linewith * 3),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 0), 2);
	oss.str(""); oss.clear();
	oss << "StdDev: " << SrvStddevStream.str();
	cv::putText(histImage, oss.str(), cv::Point(10, total_height - text_height + linewith * 4),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 0), 2);
	cv::putText(histImage, "output", cv::Point(5, total_height - text_height + linewith * 1),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 0), 2);

	// Draw the Mst_hist side
	std::ostringstream MstMeanStream, MstMedianStream, MstStddevStream;
	MstMeanStream << std::fixed << std::setprecision(1) << Mst_mean;
	if (Mst_median <= 100)
	{
		MstMedianStream << std::fixed << std::setprecision(1) << Mst_median;
	}
	else
	{
		MstMedianStream << std::fixed << std::setprecision(1) << Mst_median;
	}
	MstStddevStream << std::fixed << std::setprecision(1) << Mst_stddev;

	int Mst_x = 270; // Center-aligned position (adjust as needed)
	oss.str(""); oss.clear();
	oss << "Mean.:  " << MstMeanStream.str();
	cv::putText(histImage, oss.str(), cv::Point(Mst_x, total_height - text_height + linewith * 2),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 255), 2);
	oss.str(""); oss.clear();
	oss << "Median: " << MstMedianStream.str();
	cv::putText(histImage, oss.str(), cv::Point(Mst_x, total_height - text_height + linewith * 3),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 255), 2);
	oss.str(""); oss.clear();
	oss << "StdDev: " << MstStddevStream.str();
	cv::putText(histImage, oss.str(), cv::Point(Mst_x, total_height - text_height + linewith * 4),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 255), 2);
	cv::putText(histImage, "input", cv::Point(Mst_x - 5, total_height - text_height + linewith * 1),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 0, 255), 2);

	// Draw the Deff side (center-aligned)
	std::ostringstream DeffMeanStream, DeffMedianStream, DeffStddevStream;
	DeffMeanStream << std::fixed << std::setprecision(1) << Deff_mean;
	DeffMedianStream << std::fixed << std::setprecision(1) << Deff_median;
	DeffStddevStream << std::fixed << std::setprecision(1) << Deff_std;
	int deff_x = 530; // Center-aligned position (adjust as needed)
	oss.str(""); oss.clear();
	oss << "Mean.:  " << DeffMeanStream.str();
	cv::putText(histImage, oss.str(), cv::Point(deff_x, total_height - text_height + linewith * 2),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 160, 0), 2);
	oss.str(""); oss.clear();
	oss << "Median: " << DeffMedianStream.str();
	cv::putText(histImage, oss.str(), cv::Point(deff_x, total_height - text_height + linewith * 3),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 160, 0), 2);
	oss.str(""); oss.clear();
	oss << "StdDev: " << DeffStddevStream.str();
	cv::putText(histImage, oss.str(), cv::Point(deff_x, total_height - text_height + linewith * 4),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 160, 0), 2);
	cv::putText(histImage, "Deff", cv::Point(deff_x - 5, total_height - text_height + linewith * 1),
		cv::FONT_HERSHEY_SIMPLEX, fontsize, cv::Scalar(0, 160, 0), 2);

	Deff_median_OUT = static_cast<int>(Srv_median - Mst_median);

	int x_median_inp = cvRound((double)Mst_median * bin_w);
	cv::line(histImage, cv::Point(x_median_inp, 0), cv::Point(x_median_inp, hist_h), cv::Scalar(0, 0, 255), 2); // Green (2D)
	// Display the label to the upper-right of the line (position adjusted to fit within the histogram top)
	{
		std::string label2 = "median_inp";
		int label2_x = std::min(x_median_inp + 6, hist_w - 1 - 80); // Prevent overflow at the right edge (accounting for text width)
		int label2_y = std::max(12, 40);
		cv::putText(histImage, label2, cv::Point(label2_x, label2_y),
			cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
	}

	int x_median_out = cvRound((double)Srv_median * bin_w);
	cv::line(histImage, cv::Point(x_median_out, 0), cv::Point(x_median_out, hist_h), cv::Scalar(0, 0, 0), 2); // Green (2D)
	// Display the label to the upper-right of the line (position adjusted to fit within the histogram top)
	{
		std::string label = "median_out";
		int label_x = std::min(x_median_out + 6, hist_w - 1 - 60); // Prevent overflow at the right edge (accounting for text width)
		int label_y = std::max(12, 18);
		cv::putText(histImage, label, cv::Point(label_x, label_y),
			cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
	}

	return total_height;
}

#include <shlobj.h>

class BufferedRunLog : public std::streambuf {
public:
    explicit BufferedRunLog(bool enabled) : previous_(enabled ? std::cout.rdbuf(this) : nullptr) {}
    ~BufferedRunLog() { restore(); }

    void restore() {
        if (previous_) {
            std::cout.rdbuf(previous_);
            previous_ = nullptr;
        }
    }

    const std::string& text() const { return text_; }

protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        std::lock_guard<std::mutex> lock(mutex_);
        text_.append(data, static_cast<size_t>(count));
        return count;
    }

    int_type overflow(int_type ch) override {
        if (traits_type::eq_int_type(ch, traits_type::eof())) return traits_type::not_eof(ch);
        std::lock_guard<std::mutex> lock(mutex_);
        text_.push_back(traits_type::to_char_type(ch));
        return ch;
    }

private:
    std::mutex mutex_;
    std::string text_;
    std::streambuf* previous_;
};

static bool makeTextLogPath(const std::string& command, std::filesystem::path& path)
{
    for (unsigned char c : command) {
        if (c < 32 || std::strchr("\\/:*?\"<>|", c)) {
            std::cerr << "Text log filename contains a character not allowed on Windows." << std::endl;
            return false;
        }
    }

    wchar_t desktopPath[MAX_PATH];
    if (FAILED(SHGetFolderPathW(nullptr, CSIDL_DESKTOPDIRECTORY, nullptr, 0, desktopPath))) {
        std::cerr << "Could not locate the desktop for the text log." << std::endl;
        return false;
    }
    const std::filesystem::path directory = std::filesystem::path(desktopPath) / L"Kinoform_Optimization" / L"output";
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (error) {
        std::cerr << "Could not create the text log directory: " << error.message() << std::endl;
        return false;
    }
    path = directory / std::filesystem::path(command + ".txt");
    return true;
}

std::string getDesktopWKCGHFolder() {
	char desktopPath[MAX_PATH];
	// Get the desktop path
	if (SUCCEEDED(SHGetFolderPathA(NULL, CSIDL_DESKTOPDIRECTORY, NULL, 0, desktopPath))) {
		std::string wkCghPath = std::string(desktopPath) + "\\Kinoform_Optimization\\";
		// Create the folder if it doesn't exist
		DWORD attrib = GetFileAttributesA(wkCghPath.c_str());
		if (attrib == INVALID_FILE_ATTRIBUTES || !(attrib & FILE_ATTRIBUTE_DIRECTORY)) {
			CreateDirectoryA(wkCghPath.c_str(), NULL);
		}
		return wkCghPath;
	}
	return "";
}

string MITImg_Read(string FILE_DTOP, string FileName, Mat& grayImage)
{
	string FName_END = "NULL";
	// 1. Read the file
	// By specifying IMREAD_ANYCOLOR | IMREAD_ANYDEPTH, the floating-point (32-bit/16-bit)
	// data specific to EXR can be read while preserving it.
	std::string filename = FILE_DTOP + "192DATA\\" + FileName + ".exr";
#if MODE_CUT == 0
	std::cout << "Name of the loaded file: " << filename << std::endl;
#endif //MODE_CUT
	// To support paths with multi-byte (Japanese) characters, read the file via std::ifstream + imdecode
	cv::Mat image;
	{
		std::ifstream ifs(filename, std::ios::binary);
		if (!ifs) {
			std::cerr << "Error: The file could not be opened. (" << filename << ")" << std::endl;
			return "";
		}
		std::vector<char> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
		image = cv::imdecode(buf, cv::IMREAD_ANYCOLOR | cv::IMREAD_ANYDEPTH);
	}

	// Check whether loading succeeded
	if (image.empty()) {
		std::cerr << "Error: The file could not be loaded." << std::endl;
		return "";
	}
	// 2. Convert to a bitmap (8-bit)
	// EXR is normally 32-bit floating point, so it needs to be converted to 8-bit for display or general saving.
	cv::Mat display_image;

	// A simple conversion tends to cause blown-out highlights or crushed shadows,
	// so it's common to first fit brightness values into the 0.0-1.0 range and then multiply by 255.

	// Scaling (example that sets the max value to 255)
	normalize(image, image, 0.0, 1.0, NORM_MINMAX);// Normalize to 0.0-1.0
	image.convertTo(display_image, CV_8UC3, 255);// Convert to 0-255
	// --- Grayscale conversion process starts here ---

	// 3. Convert color images to grayscale
	cv::Mat gray_image;
	if (display_image.channels() == 1) gray_image = display_image;
	else if (display_image.channels() == 3) cv::cvtColor(display_image, gray_image, cv::COLOR_BGR2GRAY);
	else if (display_image.channels() == 4) cv::cvtColor(display_image, gray_image, cv::COLOR_BGRA2GRAY);
	else {
		std::cerr << "Unsupported image channel count: " << filename << std::endl;
		return "";
	}

	if (!prepareInputImage(gray_image, filename, grayImage)) return "";
	return filename;
}

// Function to swap FFT quadrants (equivalent to Python's np.fft.fftshift)
void fftShift(Mat& magI) {
	magI = magI(Rect(0, 0, magI.cols & -2, magI.rows & -2));
	int cx = magI.cols / 2;
	int cy = magI.rows / 2;

	Mat q0(magI, Rect(0, 0, cx, cy));   // Top-left
	Mat q1(magI, Rect(cx, 0, cx, cy));  // Top-right
	Mat q2(magI, Rect(0, cy, cx, cy));  // Bottom-left
	Mat q3(magI, Rect(cx, cy, cx, cy)); // Bottom-right

	Mat tmp;
	q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
	q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);
}

int Diffmain(
	Mat& imgRef,
	Mat& imgTest,
	string FILE_DTOP,
	int NsLoop
) {
	// 1. Load images (grayscale, treated as CV_32F)
	//Mat imgRef = imread("reference.png", IMREAD_GRAYSCALE);
	//Mat imgTest = imread("test.png", IMREAD_GRAYSCALE);

	if (imgRef.empty() || imgTest.empty()) {
		cout << "The image could not be loaded." << endl;
		return -1;
	}


	// Prepare HVS weights
	cv::Mat weights = generateHVSWeight(cv::Size(8, 8));
	// Calculate PSNR-HVS-M
	double psnrHVSM;//
	psnrHVSM = calculatePSNRHVSM(imgRef, imgTest, weights);

	Mat ref32, test32;
	imgRef.convertTo(ref32, CV_32F);
	imgTest.convertTo(test32, CV_32F);

	// 2. Compute the difference image
	Mat diff = test32 - ref32;

	// 3. Apply a window function (Hanning Window)
	// Suppresses cross-shaped noise caused by discontinuities at the image edges
	Mat hann;
	createHanningWindow(hann, diff.size(), CV_32F);
	Mat diffWindowed = diff.mul(hann);// When applying the window function

	// 4. Zero padding (extend to the optimal DFT size)
	// To increase frequency resolution, it's also possible to intentionally set a larger size (e.g. a power of 2)
	int m = 2048;// getOptimalDFTSize(diff.rows);
	int n = 2048;// getOptimalDFTSize(diff.cols);
	Mat padded;
	copyMakeBorder(diffWindowed, padded, 0, m - diff.rows, 0, n - diff.cols, BORDER_CONSTANT, Scalar::all(0));

	// 5. Perform FFT (expand into the complex plane)
	Mat planes[] = { Mat_<float>(padded), Mat::zeros(padded.size(), CV_32F) };
	Mat complexI;
	merge(planes, 2, complexI);
	dft(complexI, complexI);

	// 6. Compute the magnitude
	split(complexI, planes);
	magnitude(planes[0], planes[1], planes[0]);
	Mat magI = planes[0];

	// 7. Visualize using log scale
	magI += Scalar::all(1);
	log(magI, magI);

	// 8. Swap quadrants
	fftShift(magI);

	// 9. Normalize and display (scale to 0.0-1.0)
	normalize(magI, magI, 0, 1, NORM_MINMAX);
#if  DISP_CUT == 0
	normalize(diffWindowed, diffWindowed, 0, 1, NORM_MINMAX);
	//imshow("Input: Difference (Windowed)", diffWindowed);// Scaled for display
	//imshow("Spectrum: Error Analysis", magI);
#endif //  DISP_CUT == 0

	// Write PSNR-HVS-M onto magI (convert to 8-bit / BGR for drawing text)
	cv::Mat magI_u8;
	magI.convertTo(magI_u8, CV_8U, 255.0);

	// magI_u8: gradations 170 and below become black (0), 171 and above pass through unchanged
	cv::Mat magI_u8_masked;
	cv::threshold(magI_u8, magI_u8_masked, 170, 255, cv::THRESH_TOZERO);

	// --- Filter complexI with a frequency mask, perform inverse FFT, and convert to an image ---
// Prerequisites:
//  - complexI : complex spectrum after dft (CV_32FC2), size = padded.size()
//  - magI_u8_masked : mask (CV_8U) for the display image after fftShift(magI), size = padded.size()
// Purpose:
//  - Obtain the spatial image from an inverse FFT that keeps only the frequencies within the mask region

// 1) Convert magI_u8_masked -> mask (0/1 float)
	cv::Mat freqMask_u8;
	cv::compare(magI_u8_masked, 0, freqMask_u8, cv::CMP_GT); // 255 or 0

	cv::Mat freqMaskShifted_f;
	freqMask_u8.convertTo(freqMaskShifted_f, CV_32F, 1.0 / 255.0); // 1.0 or 0.0

	// 2) Restore the fftShift-ed mask back to the "original DFT layout" (equivalent to ifftshift)
	cv::Mat freqMask_f = freqMaskShifted_f.clone();
	fftShift(freqMask_f); // fftShift is self-inverse, so calling it again restores the original

	// 3) Apply the mask to the complex spectrum (multiply into both channels)
	std::vector<cv::Mat> cplxPlanes(2);
	cv::split(complexI, cplxPlanes);
	cplxPlanes[0] = cplxPlanes[0].mul(freqMask_f);
	cplxPlanes[1] = cplxPlanes[1].mul(freqMask_f);

	cv::Mat complexMasked;
	cv::merge(cplxPlanes, complexMasked);

	// 4) Inverse DFT (to the spatial domain)
	cv::Mat inv;
	cv::idft(complexMasked, inv, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);

	// 5) Crop padded back to the original diff size
	cv::Mat invCropped = inv(cv::Rect(0, 0, diff.cols, diff.rows)).clone();

	// 6) Normalize for display and convert to 8-bit (if needed)
	cv::Mat invVis;
	cv::normalize(invCropped, invVis, 0, 255, cv::NORM_MINMAX);
	invVis.convertTo(invVis, CV_8U);

	cv::resize(invVis, invVis, cv::Size(256, 256), 0.0, 0.0, cv::INTER_NEAREST);

	//cv::imshow("iFFT (Masked Spectrum)", invVis);
	string Wstr = std::to_string(NsLoop + 1);
	string FName_0 = FILE_DTOP + "output\\" + Wstr + "_iFFT (Masked Spectrum).bmp";
	cv::imwrite(FName_0, invVis);

	// Resize magI_u8_masked to 256x256
	cv::Mat magI_u8_256;
	cv::resize(magI_u8_masked, magI_u8_256, cv::Size(256, 256), 0.0, 0.0, cv::INTER_NEAREST);

	//imshow("MaskDiff", magI_u8_256);//For display
	string Wstri = std::to_string(NsLoop + 1);
	string FName_1 = FILE_DTOP + "output\\" + Wstri + "_MASK (Masked Spectrum).bmp";
	cv::imwrite(FName_1, magI_u8_256);

	string Ws = std::to_string(NsLoop + 1);
	string FName = FILE_DTOP + "output\\" + Ws + "(Original) Difference Image FFT.bmp";
	cv::imwrite(FName, magI_u8);

	// Overlay imgRef onto the top-left corner of magI_u8 (clip so the size doesn't overflow)
	{
		const int overlayW = std::min(imgRef.cols, magI_u8.cols);
		const int overlayH = std::min(imgRef.rows, magI_u8.rows);

		if (overlayW > 0 && overlayH > 0) {
			cv::Mat roi = magI_u8(cv::Rect(0, 0, overlayW, overlayH));
			imgRef(cv::Rect(0, 0, overlayW, overlayH)).copyTo(roi);
		}
	}

	cv::Mat magI_bgr;
	cv::cvtColor(magI_u8, magI_bgr, cv::COLOR_GRAY2BGR);

	std::ostringstream psnrText;
	psnrText << std::fixed << std::setprecision(2) << "PSNR-HVS-M = " << psnrHVSM << " dB";

	// Background (for visibility)
	const int x = 10;
	const int y = n - 30;
	const int p = 4;
	cv::putText(magI_bgr, psnrText.str(), cv::Point(x, y),
		cv::FONT_HERSHEY_SIMPLEX, p, cv::Scalar(0, 255, 255), 11, cv::LINE_AA);
	// Foreground
	cv::putText(magI_bgr, psnrText.str(), cv::Point(x, y),
		cv::FONT_HERSHEY_SIMPLEX, p, cv::Scalar(0, 0, 255), 3, cv::LINE_AA);

	// From here, use the BGR side for display
	//cv::imshow("Spectrum: Error Analysis", magI_bgr);

	string Wst = std::to_string(NsLoop + 1);
	string FName_ = FILE_DTOP + "output\\" + Wst + "_Difference Image FFT.bmp";
	cv::imwrite(FName_, magI_bgr);

	return 0;
}

static double Hdata[7][NloopMIT + REFERENCE_IMAGE_COUNT + 1];//Initialization (for storing history data)
static double HdataPSNRFloat[NloopMIT + REFERENCE_IMAGE_COUNT + 1];// PSNR of LSQ-corrected image without 8-bit rounding

// Print the average float PSNR (LSQ, no rounding) over Hdata indices [startIdx, endIdx]
void printFloatPSNRAverage(int startIdx, int endIdx)
{
	double sum = 0.0;
	int cnt = 0;
	for (int k = startIdx; k <= endIdx; ++k) {
		if (HdataPSNRFloat[k] != 0.0) { sum += HdataPSNRFloat[k]; ++cnt; }
	}
	if (cnt == 0) return;
	SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_INTENSITY);
	std::cout << std::fixed << std::setprecision(2)
		<< " PSNR(LSQ float, no rounding)= " << (sum / cnt) << "dB  [8bit rounded PSNR is shown above] (" << cnt << " images)" << std::endl;
	SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE);
}

// ============================================================
// LSQ gain/offset correction
//   Fit S' = a*S + b minimizing sum (M - (a*S + b))^2 (closed-form least squares),
//   then apply it to S in place (rounded, saturated to 8-bit).
// ============================================================
void applyLSQCorrection(const cv::Mat& M, cv::Mat& S, double& a, double& b, cv::Mat* S_float = nullptr)
{
	cv::Mat m64, s64;
	M.convertTo(m64, CV_64F);
	S.convertTo(s64, CV_64F);
	const double n = (double)s64.total();
	const double sumS = cv::sum(s64)[0];
	const double sumM = cv::sum(m64)[0];
	const double sumSS = s64.dot(s64);
	const double sumSM = s64.dot(m64);
	const double den = n * sumSS - sumS * sumS;
	if (std::abs(den) < 1e-12) { a = 1.0; b = 0.0; return; }
	a = (n * sumSM - sumS * sumM) / den;
	b = (sumM - a * sumS) / n;
	s64 = s64 * a + b;
	if (S_float) *S_float = s64.clone(); // Corrected values without 8-bit rounding
	s64.convertTo(S, CV_8U); // convertTo rounds and saturates to [0,255]
}
struct EvalResults { double psnr=0.0, ssim=0.0, de=0.0; Mat reconImg; };

// ============================================================
// (A) Revised evaluateHologram
//     - Metric computation only (aggregation block removed)
//     - Hdata write -> critical(eval)
//     - Console output -> critical(console)
// ============================================================
EvalResults evaluateHologram(
	Mat& COPYtarget_mat_M_256,
	Mat& COPYtarget_mat_S_256,
	int NsLoop,
	double Mde_physics,
	string FILE_DTOP,
	int WKKK,
	string inputCom)
{
	EvalResults res;

	// Weight matrices are computed thread-locally (no sharing)
	cv::Mat weights = generateHVSWeight(cv::Size(8, 8));

	// ===== Compute each metric thread-locally (no critical section needed) =====
	double w = calcPSNR(COPYtarget_mat_M_256, COPYtarget_mat_S_256);

	double psnrHVS = calculatePSNRHVS(COPYtarget_mat_M_256, COPYtarget_mat_S_256, weights);
	double w_hvs = std::isinf(psnrHVS) ? 0.0 : psnrHVS;

	double psnrHVSM = calculatePSNRHVSM(COPYtarget_mat_M_256, COPYtarget_mat_S_256, weights);
	double w_hvsm = std::isinf(psnrHVSM) ? 0.0 : psnrHVSM;

	double ssim_standard = getStandardSSIM(COPYtarget_mat_M_256, COPYtarget_mat_S_256);
	cv::Scalar ssim = getSSIM(COPYtarget_mat_M_256 / 255.0, COPYtarget_mat_S_256 / 255.0);

	// Correct DE to 100% when MSE=0
	double Mde_out = Mde_physics;

	// ===== Write to Hdata: protected by critical(eval) =====
#pragma omp critical(eval)
	{
		Hdata[0][NsLoop + 1] = w;
		Hdata[1][NsLoop + 1] = w_hvs;
		Hdata[2][NsLoop + 1] = w_hvsm;
		Hdata[3][NsLoop + 1] = ssim[0];
		Hdata[6][NsLoop + 1] = ssim_standard;
		Hdata[4][NsLoop + 1] = Mde_out;
		Hdata[5][NsLoop + 1] = Mde_out;
	}

	// The caller holds critical(console) for the complete result line.
	{
		SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_INTENSITY);
		std::cout << std::fixed << std::setprecision(2);
#if MODE_CUT == 0
		if (w == 0.0)
			std::cout << "PSNR(MSE=0) for Exact Match";
		else
			std::cout << "PSNR=" << w << "dB";

		if (std::isinf(psnrHVS))
			std::cout << " PSNR-HVS(MSE=0) for Exact Match";
		else
			std::cout << " PSNR-HVS=" << psnrHVS << "dB";

		if (std::isinf(psnrHVSM))
			std::cout << " PSNR-HVSM(MSE=0) for Exact Match";
		else
			std::cout << " PSNR-HVSM=" << psnrHVSM << "dB";

		std::cout << std::fixed << std::setprecision(4);
		std::cout << " Yoshikawa's Criterion SSIM=" << ssim[0]<<"("<< ssim_standard<<")";

		std::cout << std::fixed << std::setprecision(2);
		std::cout << " DE " << Mde_out << "%" << std::endl;
#endif
		//SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_INTENSITY);
		//std::cout << std::fixed << std::setprecision(2);
	}

	res.de = Mde_out;
	res.psnr = w;
	res.ssim = ssim[0];
	return res;
}


// ============================================================
// (B) Average aggregation of reference images
//     Call from the main thread after the NsLoop parallel loop ends
//     - static variable -> changed to a local variable
//     - cin.get() -> removed (to prevent deadlock)
// ============================================================
void aggregatePhotoResults()
{
	// Removed static, made local variables (safe since this is a single call after thread completion)
	double avg[7] = {};
	int    count[7] = {};
	int    ZEROcount[7] = {};

	const int startIdx = 1;
	const int endIdx = REFERENCE_IMAGE_COUNT;

	for (int i = 0; i <= 6; ++i)
	{
		double sum = 0.0;
		for (int k = startIdx; k <= endIdx; ++k) {
			sum += Hdata[i][k];
			if (Hdata[i][k] != 0.0) ++count[i];
			else                     ++ZEROcount[i];
		}
		avg[i] = (i <= 2)
			? (count[i] == 0 ? 0.0 : sum / count[i])
			: sum / REFERENCE_IMAGE_COUNT;
	}

	std::cout << " PSNR:" << count[0] << ",Z " << ZEROcount[0]
		<< " PSNR-HVS:" << count[1] << ",Z " << ZEROcount[1]
		<< " PSNR-HVSM:" << count[2] << ",Z " << ZEROcount[2]
		<< " SSIM,DE:" << count[2] << " \n";
	SetConsoleColor(FOREGROUND_RED | FOREGROUND_INTENSITY);
	if (avg[0] == 0.0) std::cout << " PSNR(MSE=0) for Exact Match";
	else               std::cout << " PSNR= " << avg[0] << "dB.";

	if (avg[1] == 0.0) std::cout << " PSNR-HVS(MSE=0) for Exact Match";
	else               std::cout << " PSNR-HVS= " << avg[1] << " dB ";

	if (avg[2] == 0.0) std::cout << " PSNR-HVSM(MSE=0) for Exact Match";
	else               std::cout << " PSNR-HVSM= " << avg[2] << " dB ";

	std::cout << std::fixed << std::setprecision(4);
	std::cout << "  SSIM(Yoshikawa's Criterion)= " << avg[3] << "  SSIM(Standard AI Criterion)= " << avg[6];
	std::cout << std::fixed << std::setprecision(2);
	//if (avg[4] == 100) std::cout << "   DE  100 (" << avg[5] << ")% ";
	//else               std::cout << "   DE  " << avg[4] << " (" << avg[5] << ")% ";
	std::cout << "   DE  " << avg[4] << " % ";
	std::cout << "Average" << std::endl;
	SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE);

	// cin.get() removed (would cause a deadlock in a parallel environment)
}


// ============================================================
// (C) Average aggregation of MIT images + imwrite
//     Call from the main thread after the NsLoop parallel loop ends
//     - static variables -> changed to local variables / std::vector
// ============================================================
void aggregateMITResults(int WKKK, const string& FILE_DTOP, const string& inputCom)
{
	const int startIdx = REFERENCE_IMAGE_COUNT + 1;
	const int endIdx = NloopMIT + REFERENCE_IMAGE_COUNT;
	const int sampleCount = endIdx - startIdx + 1;
	// Removed static, made local variables
	double avg[7] = {};
	int    count[7] = {};
	int    ZEROcount[7] = {};
	
	for (int i = 0; i <= 6; ++i)
	{
		double sum = 0.0;
		for (int k = startIdx; k <= endIdx; ++k) {
			sum += Hdata[i][k];
			if (Hdata[i][k] != 0.0) ++count[i];
			else                     ++ZEROcount[i];
		}
		avg[i] = (i <= 2)
			? (count[i] == 0 ? 0.0 : sum / count[i])
			: sum / NloopMIT;
	}

	std::cout << " PSNR:" << count[0] << ",Z " << ZEROcount[0]
		<< " PSNR-HVS:" << count[1] << ",Z " << ZEROcount[1]
		<< " PSNR-HVSM:" << count[2] << ",Z " << ZEROcount[2]
		<< " SSIM,DE:" << count[3] << "," << count[4] << " \n";

	for (int i = 0; i < 7; i++) { count[i] = 0; ZEROcount[i] = 0; }
	SetConsoleColor(FOREGROUND_RED | FOREGROUND_INTENSITY);
	if (avg[0] == 0.0) std::cout << " PSNR(MSE=0) for Exact Match";
	else               std::cout << " PSNR= " << avg[0] << "dB.";
	if (avg[1] == 0.0) std::cout << " PSNR-HVS(MSE=0) for Exact Match";
	else               std::cout << " PSNR-HVS= " << avg[1] << " dB ";
	if (avg[2] == 0.0) std::cout << " PSNR-HVSM(MSE=0) for Exact Match";
	else               std::cout << " PSNR-HVSM= " << avg[2] << " dB ";
	std::cout << std::fixed << std::setprecision(4);
	std::cout << "  SSIM(Yoshikawa's Criterion)= " << avg[3] << "  SSIM(Standard AI Criterion)= " << avg[6];
	std::cout << std::fixed << std::setprecision(2);
	//if (avg[4] == 100) std::cout << "   DE  100 % ";
	//else               std::cout << "   DE  " << avg[4] << " % ";
	std::cout << "   DE  " << avg[4] << " % ";
	std::cout << "Average" << std::endl;
	SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE);

	// --- Hdata[0] single histogram ---
	{
		const int binCount = 128;
		double minV = std::numeric_limits<double>::infinity();
		double maxV = -std::numeric_limits<double>::infinity();
		for (int k = startIdx; k <= endIdx; ++k) { minV = std::min(minV, Hdata[0][k]); maxV = std::max(maxV, Hdata[0][k]); }
		if (!std::isfinite(minV) || !std::isfinite(maxV)) { minV = 0.0; maxV = 1.0; }
		if (maxV <= minV) maxV = minV + 1.0;

		std::vector<int> hist(binCount, 0);
		const double range = maxV - minV;
		for (int k = startIdx; k <= endIdx; ++k) {
			double t = std::clamp((Hdata[0][k] - minV) / range, 0.0, 1.0);
			hist[std::clamp((int)(t * (binCount - 1) + 0.5), 0, binCount - 1)]++;
		}
		int maxCount = 1; for (int c : hist) maxCount = std::max(maxCount, c);

		const int graphW = 1400, graphH = 450, marginTop = 35, marginBottom = 70, marginLeft = 80, marginRight = 30;
		cv::Mat histImg(marginTop + graphH + marginBottom, marginLeft + graphW + marginRight, CV_8UC3, cv::Scalar(255, 255, 255));
		cv::rectangle(histImg, { marginLeft,marginTop }, { marginLeft + graphW,marginTop + graphH }, { 0,0,0 }, 1);
		const double binW = (double)graphW / binCount;
		auto yFC = [&](int c) {return marginTop + graphH - (int)((double)c * graphH / maxCount); };
		int px = marginLeft, py = yFC(hist[0]);
		for (int b = 0; b < binCount; ++b) {
			int xR = marginLeft + (int)((b + 1) * binW);
			cv::line(histImg, { px,py }, { xR,py }, { 0,0,255 }, 2, cv::LINE_AA);
			if (b + 1 < binCount) { int yN = yFC(hist[b + 1]); cv::line(histImg, { xR,py }, { xR,yN }, { 0,0,255 }, 2, cv::LINE_AA); px = xR; py = yN; }
		}
		double midV = (minV + maxV) * 0.5;
		cv::putText(histImg, cv::format("%.2f", minV), { marginLeft - 10,     marginTop + graphH + 40 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,0,0 }, 1, cv::LINE_AA);
		cv::putText(histImg, cv::format("%.2f", midV), { marginLeft + graphW / 2 - 30,marginTop + graphH + 40 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,0,0 }, 1, cv::LINE_AA);
		cv::putText(histImg, cv::format("%.2f", maxV), { marginLeft + graphW - 70,  marginTop + graphH + 40 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,0,0 }, 1, cv::LINE_AA);
		cv::putText(histImg, std::to_string(maxCount), { 10,marginTop + 12 }, cv::FONT_HERSHEY_SIMPLEX, 0.7, { 0,0,0 }, 2, cv::LINE_AA);
		cv::putText(histImg, "0", { 10,marginTop + graphH }, cv::FONT_HERSHEY_SIMPLEX, 0.7, { 0,0,0 }, 2, cv::LINE_AA);
		cv::putText(histImg,
			cv::format("Histogram of PSNR  samples=%d  bins=%d  range=[%.2f..%.2f]", sampleCount, binCount, minV, maxV),
			{ marginLeft,24 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,0,0 }, 2, cv::LINE_AA);

		std::ostringstream oss; oss << WKKK;
		cv::imwrite(FILE_DTOP + "output\\" + "Hdata0" + oss.str() + "_hist_0_to_4000_" + inputCom + ".bmp", histImg);
	}
}
int histogramMAIN(Mat& COPYtarget_mat_M_256, Mat& COPYtarget_mat_S_256,
                  Mat& intensity_roi, Mat& img_Mst, Mat& img_Srv,
                  int curSize, Mat& histImage, bool useMaxScale = false)
{
    cv::Mat Mst_hist;
    int Mst_histSize = 256;
    float Mst_range[] = { 0, 256 };
    const float* Mst_histRange = { Mst_range };
    cv::calcHist(&COPYtarget_mat_M_256, 1, 0, cv::Mat(), Mst_hist, 1, &Mst_histSize, &Mst_histRange, true, false);

    cv::Mat Srv_hist;
    int Srv_histSize = 256;
    float Srv_range[] = { 0, 256 };
    const float* Srv_histRange = { Srv_range };

    if (useMaxScale) {
        // 旧互換モード: SR内最大値を参照画像の最大値 mstMax に合わせる
        double mstMin = 0.0, mstMax = 0.0, srvMin = 0.0, srvMax = 0.0;
        cv::minMaxLoc(COPYtarget_mat_M_256, &mstMin, &mstMax);
        cv::minMaxLoc(intensity_roi, &srvMin, &srvMax);
        if (srvMax > 1e-18) {
            intensity_roi.convertTo(COPYtarget_mat_S_256, CV_8U, mstMax / srvMax);
        }
        else {
            COPYtarget_mat_S_256 = cv::Mat::zeros(intensity_roi.size(), CV_8U);
        }
    }
    else {
        // 論文2.3節準拠(既定): 参照画像に依存せず [0.0, 1.0] -> [0, 255] へ直接変換
        intensity_roi.convertTo(COPYtarget_mat_S_256, CV_8U, 255.0);
    }

    cv::calcHist(&COPYtarget_mat_S_256, 1, 0, cv::Mat(), Srv_hist, 1, &Srv_histSize, &Srv_histRange, true, false);
    COPYtarget_mat_S_256.copyTo(img_Srv);

    int Deff_median_OUT = 0;
    int hist_w = 768;
    int total_height = drawHistogram(Mst_hist, Srv_hist, histImage, Deff_median_OUT, img_Mst, img_Srv);

#if MODE_CUT == 0
#if DISP_CUT == 0
    cv::resizeWindow("Histogram", hist_w, total_height);
    cv::imshow("Histogram", histImage);
    cv::waitKey(1);
#endif
#endif

    return Deff_median_OUT;
}


// 再投稿実験用の実行設定構造体とコマンドパーサー
enum class OptMethod {
    GS_BETA, // 提案手法: ダミー領域付きGS法 (エネルギー・スケール制御 + 過緩和 beta)
    MRAF,    // 比較手法: Pasienski & DeMarco (2008) MRAF
    FULL_GS  // 比較手法: 全画面拘束GS法 (ダミー領域なし)
};

struct RunConfig {
    OptMethod method = OptMethod::GS_BETA;
    double beta = GS_BETA_VAL;     // 既定: 2.05
    double mraf_m = 0.50;          // MRAF 混合パラメータ m in (0, 1)
    int iterations = -1;           // -1 の場合はモード別既定値を使用
    int prismShiftX = 0;           // プリズム項によるX方向画素シフト量
    int prismShiftY = 0;           // プリズム項によるY方向画素シフト量
    bool useMedian = true;
    bool useLSQ = false;
    bool clipSR = false;           // true: SRのみでI_99算出, false: 全画素から算出
    bool useMaxScale = false;      // false: 論文2.3節準拠の純粋255倍, true: 旧互換
    bool saveImages = false;
    bool saveText = false;
    bool useCuda = false;
    int dummyMode = 50;            // SR比率[%] (50/60/75)
};

// "KEY=VALUE" 形式の数値をコマンド文字列から抽出する補助関数
static bool extractKeyDouble(const std::string& cmd, const std::string& key, double& outVal)
{
    size_t pos = cmd.find(key);
    if (pos == std::string::npos) return false;
    pos += key.size();
    char* endPtr = nullptr;
    double val = std::strtod(cmd.c_str() + pos, &endPtr);
    if (endPtr == cmd.c_str() + pos) return false;
    outVal = val;
    return true;
}

static RunConfig parseCommand(const std::string& cmd)
{
    RunConfig cfg;
    cfg.useMedian   = (cmd.find("nomed") == std::string::npos);
    cfg.useLSQ      = (cmd.find("lsq") != std::string::npos);
    cfg.clipSR      = (cmd.find("CLIPSR") != std::string::npos);
    cfg.useMaxScale = (cmd.find("MAXSCALE") != std::string::npos);
    cfg.saveImages  = (cmd.find("save") != std::string::npos);
    cfg.saveText    = (cmd.find("SAVETXT") != std::string::npos);
    cfg.useCuda     = (cmd.find("CUDA") != std::string::npos);

    if (cmd.find("DUMMY75") != std::string::npos)      cfg.dummyMode = 75;
    else if (cmd.find("DUMMY60") != std::string::npos) cfg.dummyMode = 60;

    if (cmd.find("FULLGS") != std::string::npos) {
        cfg.method = OptMethod::FULL_GS;
        cfg.beta = 1.0;
    }
    else if (cmd.find("MRAF") != std::string::npos) {
        cfg.method = OptMethod::MRAF;
        double mVal = 0.50;
        if (extractKeyDouble(cmd, "MRAF=", mVal)) {
            cfg.mraf_m = std::clamp(mVal, 0.01, 0.99);
        }
    }
    else {
        cfg.method = OptMethod::GS_BETA;
        double bVal = GS_BETA_VAL;
        if (extractKeyDouble(cmd, "BETA=", bVal)) {
            cfg.beta = bVal;
        }
    }

    double iterVal = -1.0;
    if (extractKeyDouble(cmd, "ITER=", iterVal) && iterVal >= 1.0) {
        cfg.iterations = static_cast<int>(std::lround(iterVal));
    }

    double sx = 0.0, sy = 0.0;
    if (extractKeyDouble(cmd, "PRISM_X=", sx)) cfg.prismShiftX = static_cast<int>(std::lround(sx));
    if (extractKeyDouble(cmd, "PRISM_Y=", sy)) cfg.prismShiftY = static_cast<int>(std::lround(sy));

    return cfg;
}

// Windows ファイル名に使えない文字やスペースを '_' へ置換
static std::string sanitizeForFilename(const std::string& s)
{
    std::string out = s;
    for (char& c : out) {
        if (c == ' ' || c == '=' || c == '/' || c == '\\' || c == ':' ||
            c == '*' || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            c = '_';
        }
    }
    return out;
}

// 2次元巡回シフト (shiftX: 右方向+, shiftY: 下方向+)
static cv::Mat cyclicShift2D(const cv::Mat& src, int shiftX, int shiftY)
{
    const int rows = src.rows;
    const int cols = src.cols;
    int sx = ((shiftX % cols) + cols) % cols;
    int sy = ((shiftY % rows) + rows) % rows;
    if (sx == 0 && sy == 0) return src.clone();

    cv::Mat dst(src.size(), src.type());
    for (int y = 0; y < rows; ++y) {
        int dstY = (y + sy) % rows;
        const uchar* sRow = src.ptr<uchar>(y);
        uchar* dRow = dst.ptr<uchar>(dstY);
        const int elemSize = static_cast<int>(src.elemSize());
        const int rightBytes = (cols - sx) * elemSize;
        const int leftBytes = sx * elemSize;
        std::memcpy(dRow + leftBytes, sRow, rightBytes);
        if (leftBytes > 0) {
            std::memcpy(dRow, sRow + rightBytes, leftBytes);
        }
    }
    return dst;
}

// 強度 |E_rec|^2 に対する厳密な99パーセンタイル・クリッピングと [0,1] 正規化
// prismShiftX/Y が非ゼロのときは、全体確認用 (shiftedVisOut) にはシフト後の像を格納し、
// 戻り値は定量評価用に元の座標へ巡回シフトし戻した強度像を返す。
cv::Mat Img_IFFT(const cv::Mat& WkP, int curSize,
                 double percentile = 0.99, int clipRows = -1,
                 int prismShiftX = 0, int prismShiftY = 0,
                 cv::Mat* shiftedVisOut = nullptr)
{
    cv::Mat complexImage;
    cv::Mat planes[2];

    // 1. 位相限定ホログラム (振幅 a=1.0, 位相 phi=2*pi*WkP)
    cv::Mat phi = WkP * (2.0 * CV_PI);
    cv::Mat mag = cv::Mat::ones(WkP.size(), CV_64F);
    cv::polarToCart(mag, phi, planes[0], planes[1]);
    cv::merge(planes, 2, complexImage);

    // 2. 1/(N_x*N_y) 正規化付き逆2次元FFT (N_x=192, N_y=384)
    cv::dft(complexImage, complexImage,
            cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_COMPLEX_OUTPUT);
    cv::split(complexImage, planes);

    // 3. 再生強度 I_raw(x, y) = |E_rec(x, y)|^2 = Re^2 + Im^2
    cv::Mat I_raw_shifted = planes[0].mul(planes[0]) + planes[1].mul(planes[1]);

    // プリズム項によるシフトを元位置へ戻した強度像 (定量評価用)
    cv::Mat I_raw = (prismShiftX != 0 || prismShiftY != 0)
                  ? cyclicShift2D(I_raw_shifted, -prismShiftX, -prismShiftY)
                  : I_raw_shifted;

    // 4. パーセンタイル算出対象領域から値を抽出
    const int roiRows = (clipRows > 0 && clipRows <= I_raw.rows) ? clipRows : I_raw.rows;
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>(roiRows) * static_cast<size_t>(I_raw.cols));
    for (int y = 0; y < roiRows; ++y) {
        const double* rowPtr = I_raw.ptr<double>(y);
        vals.insert(vals.end(), rowPtr, rowPtr + I_raw.cols);
    }

    // 5. std::nth_element で厳密な99パーセンタイル値 I_99 を O(N^2) で取得
    size_t idx = static_cast<size_t>(std::floor(percentile * static_cast<double>(vals.size() - 1)));
    idx = std::min(idx, vals.size() - 1);
    std::nth_element(vals.begin(), vals.begin() + idx, vals.end());
    const double I_99 = vals[idx];

    // 6. 論文式(2.3節): I_clip(x, y) = min(I_raw(x, y), I_99) / I_99
    cv::Mat I_clip;
    if (I_99 > 1e-18) {
        cv::min(I_raw, I_99, I_clip);
        I_clip /= I_99;
        if (shiftedVisOut) {
            cv::Mat vis;
            cv::min(I_raw_shifted, I_99, vis);
            vis /= I_99;
            *shiftedVisOut = vis;
        }
    }
    else {
        I_clip = cv::Mat::zeros(I_raw.size(), CV_64F);
        if (shiftedVisOut) *shiftedVisOut = I_clip.clone();
    }

    return I_clip;
}
void Disp_Save_img(string FName_all, Mat& COPYtarget_mat_M_256, Mat& COPYtarget_mat_S_256, Mat& img_CGH, Mat& img_all, Mat& img_Mst, Mat& img_Srv, Mat& histImage,
	string FName_Src, string FName_Mst,string FName_Srv,string FName_cgh,string FName_his, string FILE_DTOP, string inputCom,int NsLoop,int curSize)
{
	Mat WkP(curSize, curSize, CV_64F);
	Mat WkS(curSize, curSize, CV_64F);
	Mat WkT(curSize, curSize, CV_64F);
#if DISP_CUT == 0
	cv::waitKey(1);// After a wait time of 1.0 msec, the interference fringe display appears.
	cv::imshow("Master Image", COPYtarget_mat_M_256);
	cv::imshow("Target Image", COPYtarget_mat_S_256);//Display the target
	cv::waitKey(1);// After a wait time of 1.0 msec, the interference fringe display appears.
	cv::imshow("CGH", img_CGH);
	cv::waitKey(1);// After a wait time of 1.0 msec, the interference fringe display appears.
#endif //DISP_CUT
#if MODE_CUT == 0
#if DISP_CUT == 0
	cv::normalize(img_all, img_all, 0, 255, cv::NORM_MINMAX);
	cv::imshow("Overall Output Image", img_all);
	cv::waitKey(1);// After a wait time of 1.0 msec, the interference fringe display appears.
	//cv::imwrite(FName_all, img_all);
	//std::cout << "Enter any key to continue...img_ALL End" << std::endl;
	//std::cin.get(); // Wait for key input
#endif // DISP_CUT
				#endif // MODE_CUT

#if MODE_CUT == 0
	if (inputCom.find("save") != std::string::npos) {// Executed only when "save" is included
		if (NsLoop < REFERENCE_IMAGE_COUNT)// Save reference images
		{
			// Perform the save process
			//cv::normalize(img_all, img_all, 0, 255, cv::NORM_MINMAX);
			cv::imwrite(FName_all, img_all);
			cv::imwrite(FName_Src, COPYtarget_mat_S_256);
			cv::imwrite(FName_Mst, COPYtarget_mat_M_256);
			std::cout << "The image has been exported to a file." << FName_Srv << endl;
			cv::imwrite(FName_cgh, img_CGH);
			cv::imwrite(FName_his, histImage);


			// Output to a CSV file
			/*Do not remove the subsequent processing*/
			img_Srv.convertTo(WkP, CV_64F);
			string filenames = FILE_DTOP + "output\\" + std::string("Srv.csv");
			writeMatToCSV(WkP, filenames);
			//cout << "Exported to CSV file " << filenames << endl;

			// Output to a CSV file
			/*Do not remove the subsequent processing*/
			img_Mst.convertTo(WkP, CV_64F);
			filenames = FILE_DTOP + "output\\" + std::string("Mst.csv");
			writeMatToCSV(WkP, filenames);
			//cout << "Exported to CSV file " << filenames << endl;
		}
	}
	if (inputCom.find("step") != std::string::npos) // When "step" is included
	{
		std::cout << "    [step: The stop operation is skipped due to parallelization.]\n";
		//std::cout << "    Enter any other key to continue...Stop >> ";// << std::endl;
		//std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); // Clear the buffer
		//std::cin.get(); // Wait for any key input
		//std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); // Clear the buffer
	}
#endif // MODE_CUT
	return;
}
/**
 * @brief Parsevalの定理 (1/(N_x*N_y)正規化IDFT、N_x=192、N_y=384) に基づき、純粋な信号領域 SR (0 <= y < signalRows) の
 *        回折効率 DE [%] を算出する (論文2.3節 式(12)-(14)準拠)。
 */
double calculateDiffractionEfficiencyWithMask(
    const cv::Mat& holoForDE,
    int curSize,
    int signalRows,
    int prismShiftX = 0,
    int prismShiftY = 0)
{
    // 1. 量子化済みPOH (0.0-1.0) を位相 phi = 2*pi*holoForDE へ直接写像
    //    NORM_MINMAX を使うと0や255が欠けた際に位相レンジが歪むため直接乗算とする
    cv::Mat phiDE = holoForDE * (2.0 * CV_PI);
    cv::Mat magDE = cv::Mat::ones(holoForDE.size(), CV_64F); // 振幅反射率 a = 1.0
    cv::Mat holoPlanesDE[2];
    cv::polarToCart(magDE, phiDE, holoPlanesDE[0], holoPlanesDE[1]);
    cv::Mat holoComplexForDE;
    cv::merge(holoPlanesDE, 2, holoComplexForDE);

    // 2. 1/(N_x*N_y) 正規化付き逆2次元FFT (N_x=192, N_y=384; Parsevalの定理により総エネルギー P_total = 1.0)
    cv::Mat reconstructedComplexForDE;
    cv::dft(holoComplexForDE, reconstructedComplexForDE,
            cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_COMPLEX_OUTPUT);
    cv::Mat DEchannels[2];
    cv::split(reconstructedComplexForDE, DEchannels);

    // 3. 再生強度 |E_rec(x, y)|^2 = Re^2 + Im^2
    cv::Mat total_intensity_mat =
        DEchannels[0].mul(DEchannels[0]) + DEchannels[1].mul(DEchannels[1]);

    // プリズム項によるシフトがある場合は、SRの移動先に一致するよう強度配列を巡回シフト戻し
    if (prismShiftX != 0 || prismShiftY != 0) {
        total_intensity_mat = cyclicShift2D(total_intensity_mat, -prismShiftX, -prismShiftY);
    }

    // 4. 信号領域 SR (0 <= y < signalRows) 内の集光エネルギー P_SR と総エネルギー P_total
    const int srRows = std::clamp(signalRows, 1, total_intensity_mat.rows);
    const double P_total = cv::sum(total_intensity_mat)[0]; // 理論値 1.0
    const double P_SR = cv::sum(total_intensity_mat.rowRange(0, srRows))[0];

    if (P_total <= 1e-18) return 0.0;
    return (P_SR / P_total) * 100.0;
}

double REminVal, REmaxVal;
double IMminVal, IMmaxVal;
std::string inputCom;

int main(int argc, char* argv[])
{
	int WKKK = 0;

	std::string folderPath = getDesktopWKCGHFolder();
	// folderPath + "\\filename" can be used for saving files, etc.

	// Written near the beginning of the main function
	_putenv_s("OPENCV_IO_ENABLE_OPENEXR", "1");

	std::string FILE_DTOP;
	std::string computerName = getComputerName();
		FILE_DTOP = folderPath;
		std::cout << "This computer is " << computerName << "(" << FILE_DTOP << ")" << std::endl;

#if DISP_CUT == 0
	namedWindow("Input Image", WINDOW_AUTOSIZE);// Create the window
	cv::moveWindow("Input Image", 10, 100);// Specify the window position (x-coordinate, y-coordinate)
	cv::resizeWindow("Input Image", 260, 260);// Specify the window size (width, height)
	namedWindow("CGH", WINDOW_AUTOSIZE);// Create the window
	cv::moveWindow("CGH", 10 + 300 * 1, 100);// Specify the window position (x-coordinate, y-coordinate)
	cv::resizeWindow("CGH", 260, 260);// Specify the window size (width, height)

	namedWindow("Master Image", WINDOW_AUTOSIZE);// Create the window
	cv::moveWindow("Master Image", 10, 150 + 270 + 200);// Specify the window position (x-coordinate, y-coordinate)
	cv::resizeWindow("Master Image", 260, 130);// Specify the window size (width, height)
	namedWindow("Target Image", WINDOW_AUTOSIZE);// Create the window
	cv::moveWindow("Target Image", 10, 150 + 270);// Specify the window position (x-coordinate, y-coordinate)
	cv::resizeWindow("Target Image", 260, 130);// Specify the window size (width, height)
#endif //DISP_CUT
#if MODE_CUT == 0
#if DISP_CUT == 0
	namedWindow("Overall Output Image", WINDOW_AUTOSIZE);// Create the window
	cv::moveWindow("Overall Output Image", 10 + 300, 150 + 270);// Specify the window position (x-coordinate, y-coordinate)
	cv::resizeWindow("Overall Output Image", 260, 260);// Specify the window size (width, height)
	namedWindow("Histogram", WINDOW_AUTOSIZE);
	cv::moveWindow("Histogram", 10 + 300 * 2, 100);// 150 + 270);
	#endif //DISP_CUT
#endif //MODE_CUT

	DWORD elapsedall = 0;

	while (WKKK <= 99) //++++++++++++++++++++Main Math Loop++++++++++++++++++++++++
	{
		////string FName,
		////	FName_all,
		////	FName_END,
		////	FName_cgh,
		////	FName_Mst,
		////	FName_Srv_,
		////	FName_Srv,
		////	FName_Src,
		////	FName_his;//File name for image saving
		// Save current state
		std::ios::fmtflags curret_flag = std::cout.flags();

		//Pad numbers like 123 with 5 leading zeros to make 8 digits
		std::ostringstream Wss;
		Wss << std::setw(3) << std::setfill('0') << WKKK;// << "\n";
		std::string Ws(Wss.str());
		std::cout << Ws;

		WKKK++;
		//std::cout << "WKKK=" << WKKK << "  \\ \n";
Retry:
    std::cout << "Enter command (e.g., 'run CUDA BETA=2.05 ITER=90 nomed CLIPSR', "
              << "'run MRAF=0.50 ITER=119 nomed', "
              << "'run BETA=2.05 PRISM_Y=24 nomed save SAVETXT'): ";
    if (!std::getline(std::cin, inputCom)) {
        std::cerr << "Could not read a command." << std::endl;
        CoUninitialize();
        return EXIT_FAILURE;
    }
    if (inputCom.find("run") == std::string::npos) goto Retry;
    if (inputCom.find("FULLGS") != std::string::npos || inputCom.find("DUMMY60") != std::string::npos ||
        inputCom.find("DUMMY75") != std::string::npos) {
        std::cerr << "FULLGS, DUMMY60 and DUMMY75 are not supported with the 192x384 transform." << std::endl;
        goto Retry;
    }

    const RunConfig cfg = parseCommand(inputCom);
    if (cfg.useCuda) {
#ifdef CGH_ENABLE_CUDA
        std::string error;
        if (!cudaCheckDevice(error)) {
            std::cerr << "CUDA initialization failed: " << error << std::endl;
            CoUninitialize();
            return EXIT_FAILURE;
        }
#else
        std::cerr << "CUDA is not enabled in this build. Build Debug or Release x64 with EnableCuda=true." << std::endl;
        CoUninitialize();
        return EXIT_FAILURE;
#endif
    }
    const std::string safeCmdTag = sanitizeForFilename(inputCom);
    std::filesystem::path textLogPath;
    if (cfg.saveText && !makeTextLogPath(inputCom, textLogPath)) {
        CoUninitialize();
        return EXIT_FAILURE;
    }
    BufferedRunLog runLog(cfg.saveText);

    // 実行設定のサマリーを1回表示
    {
        const char* methodName = (cfg.method == OptMethod::FULL_GS) ? "FULLGS"
                               : (cfg.method == OptMethod::MRAF)    ? "MRAF"
                                                                    : "GS-beta";
        std::cout << "[Config] Method=" << methodName
                  << " backend=" << (cfg.useCuda ? "CUDA" : "CPU")
                  << " beta=";
        if (cfg.method == OptMethod::MRAF) std::cout << "not_used";
        else std::cout << cfg.beta;
        std::cout << " mraf_m=" << cfg.mraf_m
                  << " iter=" << cfg.iterations
                  << " prism=(" << cfg.prismShiftX << "," << cfg.prismShiftY << ")"
                  << " phase=FIXED(" << FIXED_INITIAL_PHASE_SEED << "+imageIndex)"
                  << " clip=" << (cfg.clipSR ? "SR" : "ALL")
                  << " median=" << (cfg.useMedian ? "ON" : "OFF")
                  << " maxScale=" << (cfg.useMaxScale ? "ON" : "OFF")
                  << std::endl;
    }

    DWORD start = timeGetTime();
    static std::atomic<int> GS_logCounter(0);
    std::atomic<bool> cudaFailed(false);

#pragma omp parallel for schedule(dynamic) if(!cfg.useCuda)
    for (int NsLoop = 0; NsLoop < NloopMIT + REFERENCE_IMAGE_COUNT; NsLoop++) {
        if (cudaFailed.load()) continue;
        const int curSize = FFT_WIDTH;

        std::string FName, FName_Mst, FName_all,
                    FName_Srv_, FName_Srv, FName_Src,
                    FName_cgh, FName_his, FName_END;

        Mat img_all(FFT_HEIGHT, FFT_WIDTH, CV_8U);
        Mat img_CGH(FFT_HEIGHT, FFT_WIDTH, CV_8U);
        Mat Trans = Mat::zeros(FFT_HEIGHT, FFT_WIDTH, CV_64F);
        cv::RNG fixedPhaseRng(FIXED_INITIAL_PHASE_SEED + static_cast<uint64_t>(NsLoop));
        fixedPhaseRng.fill(Trans, cv::RNG::UNIFORM, 0.0, 2.0 * CV_PI);

        Mat grayImage;
        Mat inputImage;
        Mat WkP = Mat::zeros(FFT_HEIGHT, FFT_WIDTH, CV_64F);

        if (NsLoop < REFERENCE_IMAGE_COUNT) {
            std::string str = std::to_string(NsLoop);
            FName      = FILE_DTOP + "output\\" + Ws + "_photo"     + str + "_" + safeCmdTag + ".bmp";
            FName_Mst  = FILE_DTOP + "output\\" + Ws + "_Mst_photo" + str + "_" + safeCmdTag + ".bmp";
            FName_all  = FILE_DTOP + "output\\" + Ws + "_ALL_photo" + str + "_" + safeCmdTag + ".bmp";
            FName_Srv_ = FILE_DTOP + "output\\" + Ws + "_Srv_photo" + str + "_" + safeCmdTag + "_";
            FName_Src  = FILE_DTOP + "output\\" + Ws + "_Src_photo" + str + "_" + safeCmdTag + ".bmp";
            FName_cgh  = FILE_DTOP + "output\\" + Ws + "_CGH_photo" + str + "_" + safeCmdTag + ".bmp";
            FName_his  = FILE_DTOP + "output\\" + Ws + "_His_photo" + str + "_" + safeCmdTag + ".bmp";

            FName_END = Img_Read(FILE_DTOP, NsLoop, grayImage);
            FName_Srv = FName_Srv_ + std::to_string(REFERENCE_IMAGE_FIRST + NsLoop) + ".png";

#pragma omp critical(console)
            {
                SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE);
                cout << "FName_END=" << FName_END << std::endl;
            }
        }
        else {
            std::ostringstream Wss_loc;
            Wss_loc << std::setw(4) << std::setfill('0') << (NsLoop - REFERENCE_IMAGE_COUNT);
            std::string Ws_loc(Wss_loc.str());
#if MODE_CUT == 0
#pragma omp critical(console)
            { std::cout << Ws_loc; }
#endif
            FName_END = MITImg_Read(FILE_DTOP, Ws_loc, grayImage);
        }
        if (FName_END.empty()) {
            std::cerr << "Input processing failed for image " << NsLoop << std::endl;
            cudaFailed.store(true);
            continue;
        }

#if DISP_CUT == 0
#pragma omp critical(gui)
        {
            cv::imshow("Input Image", grayImage);
            cv::waitKey(1);
        }
#endif

        grayImage.convertTo(inputImage, CV_64F, 1.0 / 255.0);

        // === 信号領域 (SR) 行数と反復回数の決定 ===
        const int signalRows = IMAGE_HEIGHT;
        int num_gs_iterations = 90;
        if (cfg.method != OptMethod::GS_BETA || cfg.beta <= 1.01) {
            num_gs_iterations = 119;
        }

        if (cfg.iterations > 0) {
            num_gs_iterations = cfg.iterations; // ITER= 指定時は最優先
        }

        cv::Mat A_target;
        cv::sqrt(inputImage, A_target);

        cv::Mat gs_planes[2];
        cv::Mat current_phase = Trans.clone();
        cv::Mat current_mag = A_target.clone();
        cv::Mat gs_complex, gs_holo, gs_mag, gs_phase;
        const cv::Mat mag_ones = cv::Mat::ones(FFT_HEIGHT, FFT_WIDTH, CV_64F);

        int myLogCount = GS_logCounter.fetch_add(1);
        if ((myLogCount % 50) == 0) {
#pragma omp critical(console)
            {
                std::cout << "[OPT] iter=" << num_gs_iterations
                          << " signalRows=" << signalRows
                          << " dummyRows=" << (FFT_HEIGHT - signalRows) << std::endl;
            }
        }

        // === 反復最適化ループ (GS-beta / MRAF / FULLGS 共通構造) ===
        if (cfg.useCuda) {
#ifdef CGH_ENABLE_CUDA
            CudaMethod method = CudaMethod::GsBeta;
            if (cfg.method == OptMethod::MRAF) method = CudaMethod::Mraf;
            else if (cfg.method == OptMethod::FULL_GS) method = CudaMethod::FullGs;
            gs_phase.create(FFT_HEIGHT, FFT_WIDTH, CV_64F);
            std::string error;
            if (!cudaOptimize(A_target.ptr<double>(), current_phase.ptr<double>(), gs_phase.ptr<double>(),
                              FFT_WIDTH, FFT_HEIGHT, signalRows, num_gs_iterations, method, cfg.beta, cfg.mraf_m, error)) {
                std::cerr << "CUDA optimization failed for image " << NsLoop << ": " << error << std::endl;
                cudaFailed.store(true);
                continue;
            }
#endif
        }
        else for (int iter = 0; iter < num_gs_iterations; iter++) {
            // [Step1] 物体面 -> ホログラム面へ FFT
            cv::polarToCart(current_mag, current_phase, gs_planes[0], gs_planes[1]);
            cv::merge(gs_planes, 2, gs_complex);
            cv::dft(gs_complex, gs_holo, cv::DFT_COMPLEX_OUTPUT);

            // [Step2] ホログラム面位相抽出
            cv::split(gs_holo, gs_planes);
            cv::cartToPolar(gs_planes[0], gs_planes[1], gs_mag, gs_phase);

            // [Step3] POH拘束 (振幅 a=1.0 一定)
            cv::polarToCart(mag_ones, gs_phase, gs_planes[0], gs_planes[1]);
            cv::merge(gs_planes, 2, gs_holo);

            // [Step4] ホログラム面 -> 物体面へ逆FFT (1/(N_x*N_y) 正規化、N_x=192、N_y=384)
            cv::dft(gs_holo, gs_complex, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_COMPLEX_OUTPUT);
            cv::split(gs_complex, gs_planes);
            cv::cartToPolar(gs_planes[0], gs_planes[1], gs_mag, current_phase);

            // [Step5-6] 選択手法ごとの物体面振幅更新
            if (cfg.method == OptMethod::FULL_GS) {
                // 全画面拘束GS法: ダミー領域を使わず全画素を目標振幅 A_target に強制
                A_target.copyTo(current_mag);
            }
            else if (cfg.method == OptMethod::MRAF) {
                // MRAF (Pasienski & DeMarco, 2008):
                //   SR: m * (A_target / sqrt(E_target_SR))
                //   DR: (1 - m) * (A_rec / sqrt(E_rec_all))
                double E_target_SR = 0.0, E_rec_all = 0.0;
                for (int y = 0; y < FFT_HEIGHT; ++y) {
                    const double* pA = A_target.ptr<double>(y);
                    const double* pG = gs_mag.ptr<double>(y);
                    for (int x = 0; x < curSize; ++x) {
                        if (y < signalRows) E_target_SR += pA[x] * pA[x];
                        E_rec_all += pG[x] * pG[x];
                    }
                }
                const double invNormT = (E_target_SR > 1e-18) ? (1.0 / std::sqrt(E_target_SR)) : 0.0;
                const double invNormR = (E_rec_all > 1e-18)   ? (1.0 / std::sqrt(E_rec_all))   : 0.0;
                const double m = cfg.mraf_m;

                for (int y = 0; y < FFT_HEIGHT; ++y) {
                    const double* pA = A_target.ptr<double>(y);
                    const double* pG = gs_mag.ptr<double>(y);
                    double* pC = current_mag.ptr<double>(y);
                    if (y < signalRows) {
                        for (int x = 0; x < curSize; ++x) pC[x] = m * pA[x] * invNormT;
                    }
                    else {
                        for (int x = 0; x < curSize; ++x) pC[x] = (1.0 - m) * pG[x] * invNormR;
                    }
                }
            }
            else {
                // 提案手法: エネルギー・スケール制御 S^(k) + 過緩和振幅拘束 beta (GS-beta)
                double energy_A = 0.0, energy_gs = 0.0;
                for (int y = 0; y < signalRows; ++y) {
                    const double* pA = A_target.ptr<double>(y);
                    const double* pG = gs_mag.ptr<double>(y);
                    for (int x = 0; x < curSize; ++x) {
                        energy_A  += pA[x] * pA[x];
                        energy_gs += pG[x] * pG[x];
                    }
                }
                const double scale = (energy_gs > 1e-18) ? std::sqrt(energy_A / energy_gs) : 1.0;
                const double beta = cfg.beta;

                for (int y = 0; y < FFT_HEIGHT; ++y) {
                    const double* pA = A_target.ptr<double>(y);
                    const double* pG = gs_mag.ptr<double>(y);
                    double* pC = current_mag.ptr<double>(y);
                    if (y < signalRows) {
                        for (int x = 0; x < curSize; ++x) {
                            const double relaxed = (1.0 - beta) * (pG[x] * scale) + beta * pA[x];
                            pC[x] = (relaxed > 0.0) ? relaxed : 0.0;
                        }
                    }
                    else {
                        for (int x = 0; x < curSize; ++x) {
                            pC[x] = pG[x] * scale;
                        }
                    }
                }
            }
        }

        // [Step7] プリズム項 (線形キャリア位相) の重畳と [0, 2*pi) ラップ
        // OpenCV の逆DFT exp(+j*2*pi*(ux+vy)/N) に対し、再生像を (+shiftX, +shiftY) 動かすため
        // キャリア位相は -2*pi*(fu*u + fv*v) を加算する。
        const double fu = static_cast<double>(cfg.prismShiftX) / static_cast<double>(FFT_WIDTH);
        const double fv = static_cast<double>(cfg.prismShiftY) / static_cast<double>(FFT_HEIGHT);
        for (int y = 0; y < FFT_HEIGHT; ++y) {
            const double* pPh = gs_phase.ptr<double>(y);
            double* pW = WkP.ptr<double>(y);
            for (int x = 0; x < curSize; ++x) {
                double p = pPh[x] - 2.0 * CV_PI * (fu * x + fv * y);
                p = std::fmod(p, 2.0 * CV_PI);
                if (p < 0.0) p += 2.0 * CV_PI;
                pW[x] = p / (2.0 * CV_PI); // [0.0, 1.0)
            }
        }

        // === 8ビット量子化 (OpenCV convertTo が内部で cvRound するため +0.5 は不要) ===
        const double bitDepth = 8.0;
        const double numLevels = std::pow(2.0, bitDepth) - 1.0; // 255.0
        cv::Mat WkP_scaled = WkP * numLevels;
        if (bitDepth <= 8.0) WkP_scaled.convertTo(img_CGH, CV_8U);
        else                 WkP_scaled.convertTo(img_CGH, CV_16U);

        cv::Mat holoForDE;
        img_CGH.convertTo(holoForDE, CV_64F, 1.0 / numLevels); // 厳密な量子化値 (0..255)/255

        // === 物理モデルに基づく回折効率 DE (純粋SRマスク・プリズム項対応) ===
        double Mde_physics = calculateDiffractionEfficiencyWithMask(
            holoForDE, curSize, signalRows, cfg.prismShiftX, cfg.prismShiftY);

        // === 数値再生 (強度 |E_rec|^2 に対する厳密99パーセンタイル・クリッピング) ===
        const int clipRows = cfg.clipSR ? signalRows : -1;
        cv::Mat shiftedVis;
        cv::Mat intensity_roi = Img_IFFT(
            holoForDE, curSize, 0.99, clipRows,
            cfg.prismShiftX, cfg.prismShiftY, &shiftedVis);
        shiftedVis.convertTo(img_all, CV_8U, 255.0); // 全体保存像 (プリズム項シフト位置を確認可能)

        // === 上半分の192x192を、外周1画素を黒にして評価 ===
        Mat img_Mst = grayImage.rowRange(0, IMAGE_HEIGHT).clone();
        Mat img_Srv(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8U);
        cv::rectangle(img_Mst, cv::Rect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT), cv::Scalar(0), 1);
        Mat COPYtarget_mat_M_256 = img_Mst.clone();
        intensity_roi = intensity_roi.rowRange(0, IMAGE_HEIGHT).clone();
        cv::rectangle(intensity_roi, cv::Rect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT), cv::Scalar(0), 1);

        cv::Mat histImage;
        cv::Mat COPYtarget_mat_S_256(IMAGE_HEIGHT, IMAGE_WIDTH, CV_8U);
        int Deff_median_OUT = 0;

#pragma omp critical(gui)
        {
            Deff_median_OUT = histogramMAIN(
                COPYtarget_mat_M_256, COPYtarget_mat_S_256,
                intensity_roi, img_Mst, img_Srv, curSize, histImage, cfg.useMaxScale);
        }

        if (cfg.useMedian && Deff_median_OUT != 0) {
            cv::subtract(COPYtarget_mat_S_256, cv::Scalar(Deff_median_OUT), COPYtarget_mat_S_256);
        }
        cv::rectangle(COPYtarget_mat_S_256, cv::Rect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT), cv::Scalar(0), 1);
        COPYtarget_mat_S_256.copyTo(img_Srv);

        double lsq_a = 1.0, lsq_b = 0.0, psnr_float = 0.0;
        if (cfg.useLSQ) {
            cv::Mat S_float, M_float;
            applyLSQCorrection(COPYtarget_mat_M_256, COPYtarget_mat_S_256, lsq_a, lsq_b, &S_float);
            cv::rectangle(S_float, cv::Rect(0, 0, IMAGE_WIDTH, IMAGE_HEIGHT), cv::Scalar(0), 1);
            COPYtarget_mat_M_256.convertTo(M_float, CV_64F);
            psnr_float = GetPSNR(M_float, S_float);
#pragma omp critical(eval)
            {
                HdataPSNRFloat[NsLoop + 1] = psnr_float;
            }
        }

#pragma omp critical(console)
        {
            SetConsoleColor(FOREGROUND_RED | FOREGROUND_INTENSITY);
            std::cout << "Deff_median(" << Deff_median_OUT << (cfg.useMedian ? ") " : ", OFF) ");
            if (cfg.useLSQ) {
                std::cout << std::fixed << std::setprecision(4) << "LSQ(a=" << lsq_a
                          << std::setprecision(2) << ", b=" << lsq_b << ") PSNR(float)=" << psnr_float << "dB ";
            }
            evaluateHologram(COPYtarget_mat_M_256, COPYtarget_mat_S_256,
                             NsLoop, Mde_physics, FILE_DTOP, WKKK, inputCom);
        }

#pragma omp critical(filesave)
        {
            SetConsoleColor(FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE);
			Disp_Save_img(FName_all, COPYtarget_mat_M_256, COPYtarget_mat_S_256, img_CGH, img_all,
						  img_Mst, img_Srv, histImage, FName_Src, FName_Mst, FName_Srv,
						  FName_cgh, FName_his, FILE_DTOP, inputCom, NsLoop, curSize);
		}
	}
	if (cudaFailed.load()) {
		std::cerr << "Processing stopped due to an input or CUDA error; averages were not calculated." << std::endl;
		CoUninitialize();
		return EXIT_FAILURE;
	}
		// ===== Aggregate on a single thread after the parallel loop ends =====

		// (B) Average aggregation of reference images
		aggregatePhotoResults();
		printFloatPSNRAverage(1, REFERENCE_IMAGE_COUNT);

		// (C) Average aggregation of MIT images + imwrite
		aggregateMITResults(WKKK, FILE_DTOP, inputCom);
		printFloatPSNRAverage(REFERENCE_IMAGE_COUNT + 1, NloopMIT + REFERENCE_IMAGE_COUNT);

		DWORD elapsed = (timeGetTime() - start);
		std::cout << "t=" << elapsed << "ms.(" << (elapsed / 1000.0) << "sec. " << (elapsed / 60000.0) << "min.) / " << (NloopMIT + REFERENCE_IMAGE_COUNT) << " = " << (elapsed / 1000.0) / (NloopMIT + REFERENCE_IMAGE_COUNT) << "sec[" << 1.0 / ((elapsed / 1000.0) / (NloopMIT + REFERENCE_IMAGE_COUNT)) << "fps]\n";
		std::cout << "[Command] " << inputCom << std::endl;
		if (cfg.saveText) {
			runLog.restore();
			std::ofstream logFile(textLogPath, std::ios::binary | std::ios::trunc);
			if (!logFile || !logFile.write(runLog.text().data(), static_cast<std::streamsize>(runLog.text().size()))) {
				std::cerr << "Could not write the text log." << std::endl;
				CoUninitialize();
				return EXIT_FAILURE;
			}
			logFile.close();
			if (!logFile) {
				std::cerr << "Could not finish writing the text log." << std::endl;
				CoUninitialize();
				return EXIT_FAILURE;
			}
			std::cout << "Text log saved." << std::endl;
		}
		////csv.close();
		std::cout << "Enter any key to exit..." << std::endl;
		std::cin.get(); // Wait for key input

		// Destroy the windows
		// Release COM
		CoUninitialize();
		return -1;
	}
}

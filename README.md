# Kinoform Optimization with Dummy-Area GS Method

[![Preprint](https://img.shields.io/badge/Preprint-Jxiv-blue)](https://jxiv.jst.go.jp/index.php/jxiv/preprint/view/5311)

[English](#english) | [日本語](#japanese)

---

<a id="english"></a>
## English

### Overview
This repository contains the C++ simulation code for generating highly optimized Phase-Only Holograms (Kinoforms). The proposed method utilizes the Gerchberg-Saxton (GS) algorithm with a dummy area and median correction to achieve both high diffraction efficiency **(>80%)** and high-fidelity reconstruction **(PSNR >47dB)**.

The algorithm in this repository has been updated to the dummy-area-aided GS-beta method.
This approach achieves **an average PSNR of $\color{red}{\text{49.33 dB}}$ on the latest data (8 photo images)**.
By combining median correction and LSQ gain/offset correction, it enables higher-precision evaluation than conventional methods.

This code is the official implementation for the paper:
**"Demonstration of High-Fidelity Reconstruction, High Diffraction Efficiency, and Data Loss Tolerance in Kinoforms"** 
by Masataka TOZUKA (Former Shonan Institute of Technology).

### Requirements
- **C++ Compiler**: Compatible with C++ 20 or later.
- **OpenCV**: Version 4.110 or later is recommended (Used for image I/O and matrix operations).
- **OpenMP**: Required to enable parallel processing for faster GS algorithm iterations.

To build and run this simulation, you will need the following environment and libraries:

* **OS:** Windows 11
* **IDE / Compiler:** Visual Studio Community 2026 with "Desktop development with C++" workload

### Build Instructions (Visual Studio)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sinryu-jp/Kinoform-Optimization-GS.git

2. **Open the project:**
Navigate to the msvc folder and open the `.sln` file in Visual Studio.

3. **Configure OpenCV Paths:**
Since OpenCV installation paths vary by user, you need to link it locally.

4. **Build and Run:**
Select the `Release` configuration for optimal performance, build the solution (Ctrl + Shift + B), and run the simulation.

### Repository Structure

```text
msvc/
├── CGH.sln
├── CGH_FFT.cpp
├── Project1/
│   ├── Project1.vcxproj
│   └── Project1.vcxproj.filters
└── x64/
    └── Release/
        ├── opencv_world4110.dll
        ├── Project1.exe
        └── Project1.pdb

C:/
└── opencv/
    ├── opencv_world4110.lib
    ├── opencv/
    └── opencv2/
```

### Directory Structure
- `Kinoform_Optimization/`: Please place it on the desktop (such as the executable file).
- `src/`: Source code (`CGH_FFT.cpp`)
- `data/`: Input image files for verification (e.g., SIT logo)
- `output/`: Directory for saving the generated CGH and reconstructed images

### About the dataset
For the large‑scale evaluation of this simulation, we use the MIT‑CGH‑4K dataset.
Because the full set of 4,000 images has a large file size, it is not included in this repository (only a few sample images for functionality checks are stored in the data/ directory).
To perform a complete reproduction of the experiments, please download the dataset （`/*_192`）from the official website below, place all images into the data/ folder, and then run the program.
- MIT-CGH-4K Dataset: https://github.com/liangs111/tensor_holography

## Usage


https://github.com/user-attachments/assets/9dbe90a5-bd16-4819-becc-85681aa8a9cf



### Important Notes on Calculation
**Diffraction Efficiency (DE):** 
In this simulation, the physical model of the LCOS device is assumed to have an amplitude reflectance of a=1.0. When calculating the diffraction efficiency, the total sum of the intensity hologram `sum(I)` is used as the denominator, avoiding the use of `sum_input + reference_energy`.

### List of Command Combinations (A table summarizing the ON/OFF combinations for each correction and their effects.)

|Input Command Example|Enabled Features|Description of Operation|
| :--- | :---: | :--- |
|**`run`**|Standard Execution<br> $\color{blue}{\text{Median Correction: ON}}$<br>$\color{blue}{\text{LSQ Correction: OFF}}$ | Executes the GS algorithm with a dummy area and applies only background lifting correction to the reconstructed image by subtracting the median difference.|
| **`run_lsq`** | Standard Execution + LSQ Correction<br> $\color{blue}{\text{Median Correction: ON}}$<br>$\color{blue}{\text{LSQ Correction: ON}}$ |"After suppressing the background using median correction, applies gain/offset correction (LSQ) that minimizes the residual sum of squares with the reference image, and calculates the PSNR."|
| **`run_nomed`** | Standard Execution + Median Correction OFF<br> $\color{blue}{\text{Median Correction: OFF}}$<br>$\color{blue}{\text{LSQ Correction: OFF}}$ |"Skips the subtraction of the median difference. Outputs and evaluates the reconstructed image while maintaining the ""raw brightness lifting"" (noise and zero-order light components)."|
| **`run_lsq_nomed`** | Standard Execution + Median Correction OFF + LSQ Correction<br> $\color{blue}{\text{Median Correction: OFF}}$<br>$\color{blue}{\text{LSQ Correction: ON}}$ |"Applies direct LSQ correction (linear fitting) for evaluation on the ""raw reconstructed image"" where median correction was skipped."|

## Experimental Results
![4k_results_20260820a.jpg](Kinoform_Optimization/results/4k_results_20260820a.jpg)

The proposed Dummy-Area-aided GS algorithm and the present image-processing simulation significantly improve reconstruction quality compared to conventional GS and fully constrained GS methods.
By preserving the target amplitude in the signal region and adaptively scaling the dummy region,
the method strikes an optimal balance, achieving high diffraction efficiency while maintaining superior visual fidelity.

Across 4000 test images, the proposed method consistently achieved:

- **PSNR**: 41.0 – 51.9 dB
- **SSIM**: 0.98 – 0.99 (Average)
- **DE(Diffraction Efficiency)**: 81.6% (Average)
- **PSNR-HVS**: 53.6 dB (Average)

These results demonstrate the robustness and practical applicability of the method
for high-quality phase-only hologram generation.

![results/photo2_photo4_gs.jpg](Kinoform_Optimization/results/photo2_photo4_gs.jpg)

### Comparison of Reconstruction Quality

#### Input Image (Photo 2)

* #### Proposed Method(Dummy-Area-aided GS-beta and LSQ gain/offset correction):
  * PSNR: **$\color{red}{\text{46.76}}$** dB  
  * SSIM: **0.9941**  
  * DE: **82.87**%

* #### Proposed Method(Dummy-Area-aided GS):
  * PSNR: 46.684 dB  
  * SSIM: 0.9862  
  * DE: 81.90%

* #### Conventional GS Method:
  * PSNR: 20.394 dB  
  * SSIM: 0.6784  
  * DE: 98.60%

---

#### Input Image (Photo 4)

* #### Proposed Method(Dummy-Area-aided GS-beta and LSQ gain/offset correction):
  * PSNR: **$\color{red}{\text{48.60}}$** dB  
  * SSIM: **0.9978**  
  * DE: **82.62**%

* #### Proposed Method(Dummy-Area-aided GS):
  * PSNR: 45.09 dB  
  * SSIM: 0.9852  
  * DE: 81.69%

* #### Conventional GS Method:
  * PSNR: 20.464 dB  
  * SSIM: 0.7356  
  * DE: 98.48%

---
### Dummy-Area-aided GS Algorithm with Energy Scaling 
![Algorithm.jpg](Kinoform_Optimization/results/Algorithm.jpg)

---

<details>
<summary> 📒[<strong>Previous version</strong> of the algorithm] details of Algorithm A-1 (more)</summary>

```text 
This is for the case where the executable files are TxtOnly0820a.exe and ImgDisp0820a.exe.
● Algorithm A-1: Dummy-Area-aided GS Algorithm with Energy Scaling (English version)

--------------------------------------------------------------------------------------------------------------
Input : Input image I_in (N x N) (upper half: signal region SR, lower half: dummy region DR)
Output : 8-bit quantized POH H_quant (0-255), reconstructed image I_rec
--------------------------------------------------------------------------------------------------------------
 1: A_target(x, y) <- sqrt(I_in(x, y))                      // Create target amplitude
 2: phi(x, y) <- UniformRandom(0, 2*pi)                     // Assign initial random phase
 3: A_current(x, y) <- A_target(x, y)
 4: for iter = 1 to N_iter (119 times) do
 5:     E_obj(x, y) <- A_current(x, y) * exp(j * phi(x, y)) // Complex amplitude on object plane
 6:     E_holo(u, v) <- FFT2D(E_obj(x, y))                  // Propagate to hologram plane
 7:     theta(u, v) <- arg(E_holo(u, v))                    // Phase extraction
 8:     E_holo_POH(u, v) <- 1.0 * exp(j * theta(u, v))      // POH constraint (amplitude = 1.0)
 9:     E_rec(x, y) <- IFFT2D_scaled(E_holo_POH(u, v))      // Back-propagate to object plane
10:     A_rec(x, y) <- |E_rec(x, y)|
11:     phi(x, y) <- arg(E_rec(x, y))                       // Update phase for next iteration
12:     
13:     // Calculate scale factor S based on the energy ratio in the signal region
14: 　S <- sqrt( sum_{(x,y) in SR} (A_target(x,y))^2 / sum_{(x,y) in SR} (A_rec(x,y))^2 )
15:     
16:     // Update object-plane amplitude (release excess energy into the dummy region)
17:     for each pixel (x, y) do
18:         if (x, y) in SR (y < N/2) then
19:             A_current(x, y) <- A_target(x, y)
20:         else
21:             A_current(x, y) <- A_rec(x, y) * S
22:         end if
23:     end for
24: end for
25: phi_norm(u, v) <- (mod(theta(u, v), 2*pi)) / (2*pi)
26: H_quant(u, v) <- round(phi_norm(u, v) * 255.0)               // 8-bit quantization
27: I_raw(x, y) <- |IFFT2D_scaled(1.0 * exp(j * (H_quant / 255.0 * 2*pi)))|^2
28: I_clipped(x, y) <- ClipTop0.01Percent(I_raw(x, y))            // Intensity clipping
29: Deff_median <- Median(I_clipped_{SR}) - Median(I_in_{SR})     // Median difference
30: I_rec(x, y) <- I_clipped(x, y) - Deff_median                  // Median-corrected output
----------------------------------------------------------------------------------------------------------
```
</details>

```text

The algorithm in this repository has been updated to the dummy-area-aided GS-beta method.
This approach achieves an average PSNR of 49.33 dB on the latest data (8 photo images).
By combining median correction and LSQ gain/offset correction, it enables higher-precision evaluation than conventional methods.

This is for the case where the executable files are TxtOnly1025a.exe and ImgDisp1025a.exe.
● Algorithm A-2: Dummy-Area-aided GS-beta Algorithm with Energy Scaling (English version)

--------------------------------------------------------------------------------------------------------------
Input : Input image I_in (N x N) (upper part: signal region SR, lower part: dummy region DR)
        Relaxation parameter beta (e.g., 2.05)
        Number of iterations N_iter (e.g., 90 for SR 50%, 251 for SR 60%, 470 for SR 75%)
Output : Quantized POH H_quant (0-255), reconstructed image I_rec
--------------------------------------------------------------------------------------------------------------
 1: A_target(x, y) <- sqrt(I_in(x, y))                      // Create target amplitude
 2: phi(x, y) <- UniformRandom(0, 2*pi)                     // Assign initial random phase
 3: A_current(x, y) <- A_target(x, y)
 4: for iter = 1 to N_iter do
 5:     E_obj(x, y) <- A_current(x, y) * exp(j * phi(x, y)) // Complex amplitude on object plane
 6:     E_holo(u, v) <- FFT2D(E_obj(x, y))                  // Propagate to hologram plane
 7:     theta(u, v) <- arg(E_holo(u, v))                    // Phase extraction
 8:     E_holo_POH(u, v) <- 1.0 * exp(j * theta(u, v))      // POH constraint (amplitude = 1.0)
 9:     E_rec(x, y) <- IFFT2D_scaled(E_holo_POH(u, v))      // Back-propagate to object plane
10:     A_rec(x, y) <- |E_rec(x, y)|
11:     phi(x, y) <- arg(E_rec(x, y))                       // Update phase for next iteration
12:     
13:     // Calculate scale factor S based on the energy ratio in the signal region
14:     S <- sqrt( sum_{(x,y) in SR} (A_target(x,y))^2 / sum_{(x,y) in SR} (A_rec(x,y))^2 )
15:     
16:     // Update object-plane amplitude (GS-beta constraint for SR, energy release for DR)
17:     for each pixel (x, y) do
18:         if (x, y) in SR then
19:             relaxed <- (1.0 - beta) * A_rec(x, y) * S + beta * A_target(x, y)
20:             A_current(x, y) <- max(0, relaxed)          // GS-beta constraint
21:         else
22:             A_current(x, y) <- A_rec(x, y) * S          // Dummy region energy release
23:         end if
24:     end for
25: end for
26: phi_norm(u, v) <- (mod(theta(u, v), 2*pi)) / (2*pi)
27: H_quant(u, v) <- round(phi_norm(u, v) * 255.0)                // 8-bit quantization
28: I_raw(x, y) <- |IFFT2D_scaled(1.0 * exp(j * (H_quant / 255.0 * 2*pi)))|^2
29: I_clipped(x, y) <- ReplaceTop1PercentWithMin(I_raw(x, y))    // Intensity clipping (replace top 1% with min value)
30: I_scaled(x, y) <- Scale(I_clipped(x, y)) to match max(I_in)  // Max-value scaling
31: Deff_median <- Median(I_scaled_{SR}) - Median(I_in_{SR})     // Median difference
32: I_rec_tmp(x, y) <- I_scaled(x, y) - Deff_median              // Median-corrected output (if "nomed" is OFF)
33: I_rec(x, y) <- a * I_rec_tmp(x, y) + b                       // LSQ gain/offset correction (if "lsq" is ON)
--------------------------------------------------------------------------------------------------------------
```

### Citation
If you find this code useful in your research, please consider citing our preprint on Jxiv:
```text
@article{Tozuka2026,
  title={Demonstration of High-Fidelity Reconstruction, High Diffraction Efficiency, and Data Loss Tolerance in Kinoforms},
  author={Masataka Tozuka},
  journal={Jxiv},
  year={2026},
  url={ https://jxiv.jst.go.jp/index.php/jxiv/preprint/view/5311 }
}
```
（※URL：https://jxiv.jst.go.jp/index.php/jxiv/preprint/view/5311 ）
## Update History
* **2026-08-01**
  * **Bug Fix:** Fixed an incorrect denominator in the loop's average calculation (changed the divisor from 4001 to 4000).
  * **Performance Improvement:** Removed unused functions to reduce function call overhead.
  * **Improved Readability:** Standardized variable usage and revised/added English comments in the source code.
  * **File Update:** Updated the executable files to the latest version (TxtOnly0801a.exe / ImgDisp0801a.exe).
* **2026-08-20**
  * **Improved Readability:** By modularizing and standardizing the diffraction efficiency (DE) calculation into the calculateDiffractionEfficiencyWithMask function, code readability and the maintainability of the evaluation logic have been significantly improved.
  *  **File Update:** Updated the executable files to the latest version (TxtOnly0820a.exe / ImgDisp0820a.exe).
* **2026-08-24**
  * **Addition of Experimental Results**
* **2026-08-26**
  * **Addition of LICENSE:** Add MIT license and license notice to README
* **2026-09-08**
  * **Add Visual Studio project files:** Created a new `msvc` folder and added `.sln`, `.vcxproj`, and `.vcxproj.filters` to support compilation in Visual Studio.
* **2026-09-09**
  *  Added detailed build requirements and step-by-step instructions for Visual Studio.
  *  Added the repository structure and an example of local OpenCV directory configuration.
* **2026-09-11**
  *  An English version of the algorithm was added to the experimental results section.
* **2026-10-25**
  * Updated the algorithm to the dummy-area-aided GS-beta method.
  * Enabled higher-precision evaluation than conventional methods by combining median and LSQ gain/offset corrections.
* **2026-10-26**
  * Added the Usage.
* **2026-12-27**
  * Added CUDA-enabled code and related files.
---

## LICENSE
This project is licensed under the  [MIT License](LICENSE) , see the LICENSE file for details.

<a id="japanese"></a>
## 日本語

### 概要
本リポジトリは、高画質なキノフォーム（位相限定型ホログラム）を生成するためのC++シミュレーションコードです。ダミー領域付きGS法（Gerchberg-Saxton algorithm）と中央値補正を用いることで、高回折効率 **（80%超）** と高忠実度再生 **（PSNR 47dB超）** の完全な両立を実現しています。

当リポジトリのアルゴリズムをダミー領域付きGS-β法にアップデートしました。
本手法により、最新データ（写真画像8枚）において平均PSNR **$\color{red}{\text{49.33 dB}}$**  を達成しています。
メディアン補正とLSQゲイン・オフセット補正を組み合わせることで、従来手法よりも高精度な評価が可能です。

本コードは、以下の論文の公式実装です。
**「キノフォームの高忠実度・高回折効率化およびデータ欠損耐性の実証」**
著者: 戸塚 真隆（元湘南工科大学工学部）

### 動作環境・依存ライブラリ
- **C++ コンパイラ**: C++ 20 以上
- **OpenCV**: バージョン4.110系を推奨（画像の入出力や行列計算に使用）
- **OpenMP**: GS法の反復計算を高速化するため、コンパイル時に有効化してください。

### フォルダ構成
- `Kinoform_Optimization/`: ディスクトップに置いてください（実行ファイルなど）
- `src/`: ソースコード（`CGH_FFT.cpp`）
- `data/`: 検証用の入力画像ファイル（SITロゴ画像など）
- `output/`: 生成されたCGHや再生画像の出力先

### データセットについて
本シミュレーションの大規模な評価には、MIT-CGH-4K データセットを使用しています。
データセットの全画像（4,000枚）はファイルサイズが大きいため、本リポジトリには含まれていません（動作確認用の数枚のみ `data/` に格納しています）。

完全な追試を行う場合は、以下の公式サイトからデータセット（`/*_192`）をダウンロードし、画像を `data/` フォルダ内に配置してからプログラムを実行してください。
- MIT-CGH-4K Dataset: https://github.com/liangs111/tensor_holography

### アプリケーションの使い方


https://github.com/user-attachments/assets/aec17871-8b15-4289-87c3-1767eef83cc8



### 計算における重要な前提条件
**回折効率（DE）の算出について：**
本シミュレーションでは、LCOSデバイスの実態に合わせた物理モデル（振幅反射率 a=1.0）を前提としています。回折効率を算出する際、分母に `sum_input + reference_energy` を使用するのではなく、強度ホログラム `I(x)` の総和である `sum(I)` を分母として計算しています。追試を行う際はこの条件にご留意ください。

### 引用について
本コードを研究等で活用される場合は、Jxivにて公開中のプレプリントの引用をお願いいたします。

（※URL：https://jxiv.jst.go.jp/index.php/jxiv/preprint/view/5311 ）

## 更新履歴 (Update History)
* **2026-08-01**
  * **バグ修正:** ループ処理における平均計算の分母の誤り（4001回で除算していた箇所を4000回に修正）を修正しました。
  * **パフォーマンス改善:** 未使用の関数を削除し、関数呼び出しのオーバーヘッドを削減しました。
  * **コードの可読性向上:** 変数の使用方法を統一し、ソースコード内の英語コメントを加筆・修正しました。
  * **ファイル更新:** 実行ファイル名を最新版（TxtOnly0801a.exe / ImgDisp0801a.exe）に更新しました。
* **2026-08-20**
  * **コードの可読性向上:** 回折効率（DE: Diffraction Efficiency）の算出処理を calculateDiffractionEfficiencyWithMask 関数として共通化・モジュール化したことで、コードの可読性および評価ロジックの保守性が大幅に向上しました。
  * **ファイル更新:** 実行ファイル名を最新版（TxtOnly0820a.exe / ImgDisp0820a.exe）に更新しました。
* **2026-08-24**
  * **実験結果の追加**
* **2026-08-26**
  * **ライセンスの追加:**　ライセンスを追加し、READMEを更新
* **2026-09-08**
  * **Visual Studioプロジェクトファイルの追加:**　新しく `msvc` という名前のフォルダーを作成し、コンパイル環境構築のために `.sln`、`.vcxproj`、`.vcxproj.filters` の3つのファイルを追加しました。
* **2026-10-26**
  * **概要の新規仕様の追加**
* **2026-12-27**
  * CUDAに対応したコード等を公開しました。
---
## ライセンス (License)

本プロジェクトのソースコードは [MITライセンス](LICENSE) のもとで公開されています。
詳細については、リポジトリ内の `LICENSE` ファイルをご確認ください。

# CGH FFT CPU / CUDA

Windows x64 向けの計算機合成ホログラム生成プログラムです。CPU（OpenMP）または CUDA / cuFFT により、192×384 の変換領域で GS-beta 法または MRAF 法を実行します。

## 必要な環境

- Windows x64、Visual Studio 2026 の C++ デスクトップ開発、MSVC v145、および Windows 10 SDK
- OpenCV 4.14.0 の x64 版ヘッダー、`opencv_world4140.lib` と DLL。Debug ビルドには対応する `opencv_world4140d.lib` と DLL も必要です。OpenEXR を使用できる OpenCV を用意してください。
- CUDA ビルドの場合は CUDA Toolkit 13.5、対応する NVIDIA ドライバーと GPU。生成コードは Compute Capability 8.9 向けです。

OpenCV、CUDA、入力画像およびビルド済みバイナリはこのフォルダーに含まれません。各依存関係は別途入手し、それぞれのライセンスを確認してください。

## ビルド

`CGH.sln` を Visual Studio で開き、`Release | x64` または `Debug | x64` を選択します。既定の OpenCV ディレクトリは以下です。実際のインストール先が異なる場合は、Visual Studio の起動前に同名の環境変数を設定するか、MSBuild の `/p:` で指定してください。

| プロパティ | 既定値 | 内容 |
| --- | --- | --- |
| `OpenCVIncludeDir` | `C:\opencv` | `opencv2` フォルダーを含むディレクトリ |
| `OpenCVLibDir` | `C:\opencv\build\x64\vc16\lib` | OpenCV の `.lib` を含むディレクトリ |
| `OpenCVBinDir` | `C:\opencv\build\x64\vc16\bin` | OpenCV の DLL を含むディレクトリ |

CUDA は既定で有効です。`CUDA_PATH` は CUDA Toolkit 13.5 を指す必要があります。CPU 専用でビルドする場合は Visual Studio 起動前に環境変数 `EnableCuda=false` を設定するか、Visual Studio の開発者コマンドプロンプトで次を実行します。

```bat
msbuild CGH.sln /p:Configuration=Release /p:Platform=x64 /p:EnableCuda=false
```

CUDA 有効版は `/p:EnableCuda=true` で指定できます。Visual Studio のデバッガー起動時は `OpenCVBinDir` と CUDA の `bin\x64` を DLL 検索パスに追加します。エクスプローラーやコマンドラインから起動する場合は、必要な DLL のディレクトリを自分で `PATH` に追加してください。CUDA 有効版では CPU 実行時にも cuFFT DLL が必要です。

## 実行

デスクトップの `Kinoform_Optimization\192DATA` に 192×192 の画像を準備します。参照画像は `4000.png`〜`4012.png`、MIT 画像は `0000.exr`〜`3999.exr` です。データセットは付属しません。使用する画像の公開・利用権限は各自確認してください。`save` を使用する場合は `Kinoform_Optimization\output` を用意してください。

実行後の入力例：

```text
run BETA=2.05 ITER=90 nomed
run CUDA MRAF=0.50 ITER=119 nomed
run CUDA BETA=2.05 ITER=90 nomed CLIPSR lsq
```

CUDA を指定しない場合は CPU で実行します。CUDA を指定して使用できない場合はエラー終了します。`save` は画像や CSV、`SAVETXT` は出力ログを保存します。
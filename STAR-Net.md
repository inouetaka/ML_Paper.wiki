# STAR-Net: A SpaTial Attention Residue Network for Scene Text Recognition
Wei Liu1/wliu@cs.hku.hk   
Chaofeng Chen1/cfchen@cs.hku.hk   
Kwan-Yee K. Wong1/kykwong@cs.hku.hk   
Zhizhong Su2/suzhizhong@baidu.com   
Junyu Han2/hanjunyu@baidu.com   
1. Department of Computer Science The University of Hong Kong, HK
2. Institution of Deep Learning Baidu Inc, Beijing

## 要旨
この論文では、シーンテキストを認識するためのA SpaTial Attention Residue Network(STAR-Net)を紹介します。   
STAR-Netは空間変換を使用して自然画像のテキストの歪みを除去する空間注目メカニズムを備えています。   
これにより後段の特徴抽出機能は、歪みに左右されることなく、修正されたテキスト領域に集中できます。   
またSTAR-Netは残差畳み込みブロックを活用して、非常に深い特徴抽出機能を構築します。これは、このきめの細かい認識タスクのための識別テキスト特徴の抽出に不可欠です。   
STAR-Netは、空間注目メカニズムと残差畳み込みブロックを組み合わせた、シーンテキスト認識用の最も深いend2endのトレーニング可能なニューラルネットワークです。   
実験結果は、STAR-Netは歪みの少ないシーンテキストの最先端の結果に匹敵するパフォーマンスを達成し、かなりの歪みのあるシーンテキストの従来の方法よりも優れていることを示しています。

## 1.序論
シーンテキスト認識とはさまざまな種類の自然画像に現れる単語を認識することです。   
多くの現実世界のアプリケーションが自然のテキスト画像に埋め込まれた豊富なセマンティック情報から恩恵を得ることができるため、これは大きな注目を集めています。   
例としては、自動運転車、視覚障害者向けのテキスト読み上げデバイス、画像ベースの機械翻訳ソフトウェアなどがあります。   
近年、厳しい歪みのないきっちりと区切られたテキスト画像に対して、シーンテキスト認識の大幅な進歩がありました[15、19、20、38]。   
ただし、一般的な自然画像では、文字が画像全体を占めないことが多く、さまざまな種類の歪みに悩まされます(図1（a）を参照)。   
したがって、そのような緩やかに境界付けられ歪んだシーンテキストを処理できる認識機能を構築することは、未解決の課題です。   
![figure1](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/figure_1.png)   
`Figure 1:いくつかの公開ベンチマークデータセットからのテキスト画像と、空間アテンションモジュールによって修正された画像。    
(a)上部には、境界がはっきりしている水平および正面の4つのテキスト画像があります。下部には、さまざまな種類の歪みのあるテキスト画像があります。      
(b)さまざまな種類の歪みのあるテキスト画像は、空間注目メカニズムによって修正されます。`

テキスト認識の空間的歪みを処理する問題に関しては、文献は比較的少ない。 Phan et al[30]は、透過シーンテキストを認識するための不変の特徴としてSIFT記述子を使用しました。   
手作りの特徴を使用する代わりに、修正に必要な変換パラメーターを直接出力できる空間的注意メカニズムを使用して、この問題に取り組みます。   
図1(b)は、空間注目メカニズムを使用したいくつかの調整結果を示しています。 この空間注目メカニズムは、歪んだテキスト領域を認識に適した標準的な形に変換します。   
これにより、境界が緩やかでひどく歪んだテキストを認識する際の困難が大幅に軽減されます。   
この論文の準備中に、Shi et al.[33]が歪んだテキスト領域を処理するための同様のアイデアを公開しました。 LeeとOsindero[24]の研究と同様に、彼らはニューラル機械翻訳からのRNNベースのアテンションモデルを導入しました[7、35]。 彼らのRNNベースのアテンションモデルは、入力画像から抽出された特徴を対応するラベルのシーケンスに変換する方法に焦点を合わせました。シーンテキスト認識では、これは画像ベースのシーケンス間分類の問題と見なすことができます。 RNNベースのアテンションモデルを使用して、抽出されたテキスト特徴の変換方法に焦点を当てる代わりに、空間注目メカニズムと残差学習戦略を使用したテキスト領域からの代表的な画像ベースの特徴抽出の重要性を強調します[14]。

本論文では、制約のないシーンテキスト認識のための空間注目メカニズムを備えた新しいディープ残差ネットワークを提案する。ネットワークにSpaTial Attention Residue Network（STAR-Net）という名前を付けます。　　　
一方では、空間的注意をネットワークに導入するために、空間変換モジュール[21]を採用しています。これにより、後続の特徴抽出機能が、空間的な歪みを許容するのではなく、判別可能なテキスト特徴の抽出に最大限に活用されることが保証されます。　　　
一方、最近の画像分類における残差学習の成功[14、36]により、代表的な画像特徴の学習におけるその強力な能力を実証しているため、残差畳み込みブロックを採用してます[ 24、32、33]。　　　
このような深い特徴抽出器は、このきめの細かい認識タスクに適した識別テキストの特徴を抽出できます。この仕事の主な貢献は　　　
1. シーンテキスト認識のための空間注意メカニズムと残差学習を統合した新しいディープニューラルネットワークであるSTAR-Netはエンドツーエンドのトレーニング可能です。実験結果は、かなり歪んだ境界のテキスト画像に対して、他の最先端の方法よりも優れていることを示しています。

2. 直接の管理を必要とせずにテキスト領域の位置を特定し、その幾何学的な歪みを同時に解消できる空間注目メカニズム。 この空間注目メカニズムは、歪んだテキスト領域を認識に適した標準的な形に変換します。 これにより緩やかに境界付けられ、ひどく歪んだテキストを認識する際の困難が大幅に緩和され、後続の特徴抽出機能は、空間的な歪みを許容するのではなく、判別可能なテキスト特徴の抽出に全力を注ぐことができます。　　　

3. .深い特徴抽出器は、残差畳み込み層に基づいて構築され、非常に深い畳み込み層と1つの再帰層（BLSTM）[11]が、コネクショニスト時間分類（CTC）[13]のパラメーター化されていない管理の下で最適化されています。 残差畳み込み層がシーンテキスト認識の強力な機能を示すのはこれが初めてであることに注意してください。

## 2 方法論
次のセクションでは、STAR-Netの3つの主要コンポーネント、つまり空間変換器（セクション2.1）、残基特徴抽出器（セクション2.2）、およびコネクショニストの時間分類（セクション2.3）について詳しく説明します。 図2は、STAR-Netの全体的なアーキテクチャを示しています。
![figure2](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/figure_2.png) 
`Figure 2:シーンテキスト認識用のSTAR-Netの概要。(a)空間的注意メカニズム (b)残差特徴抽出器 幅の異なる残差畳み込み層は、特徴チャネルの異なるサイズを表します。(c)コネクショニストの時間的分類。` 

## 2.1 空間変換器
空間変換器は緩やかに境界付けられ歪んだテキスト領域をより厳密に境界付けられ修正されたテキスト領域に変換することにより空間注目メカニズムを導入します。 これにより、後続の特徴抽出機能は、空間的な歪みを許容するのではなく、識別テキストの特徴の抽出に完全に集中できます。   
空間変換器は、局在化ネットワーク、サンプラー、および補間器の3つの部分で構成されています(図3(a)を参照)。 局在化ネットワークを使用して、元のテキスト画像が示す歪みを判断し対応する変換パラメーターを出力します。 これらのパラメーターに基づいて、サンプラーは入力画像上のサンプリングポイントを特定します。これは、対象となるテキスト領域を明示的に定義します。 最後に、補間器は、各サンプリングポイントに最も近い4つのピクセルの強度値を補間することにより、出力イメージを生成します。 説明を簡単にするために、アフィン変換を備えた空間変換器を使用してアイデアを説明します。

`Localisation Network`: 局在化ネットワークは、入力として幅Wと高さHを持つ元のグレーイメージ![formula1](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_1_sub.png) を取り、アフィン変換のパラメーターを直接出力します。
![formula1](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_1.png)   
この作業では、局在化ネットワークθ(･)は、すべての変換パラメーターを予測する最終回帰層を含む畳み込みニューラルネットワークの形式を取ります。 変換パラメーターに対する直接の管理はありません。 ネットワークは、認識目的関数から逆伝播された勾配に従って、さまざまな入力に適したパラメーターを学習するようにトレーニングされます（式7）。

`Sampler`: サンプラーは、出力画像![formula2_sub1](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_2_sub1.png)(つまり、補正された画像)のすべてのピクセルについて、入力画像上のサンプリングポイントを見つけることを目的としています。 次に、出力画像上のピクセル![formula2_sub3](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_2_sub3.png)の入力画像上のサンプリングポイント![formula2_sub2](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_2_sub2.png)は、式(2)のパラメーターθ(I)を使用して計算できます。 1次のように、
![formula2](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_2.png)

補間器は、サンプリングポイント![formula2_sub2](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_2_sub2.png)に最も近い入力画像の4つのピクセルの強度値から、出力画像のピクセル![formula2_sub2](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_2_sub3.png)の強度値を生成します。 この作業では、バイリニア補間を使用して、最も近い4つのピクセルの強度値から強度値を計算します。
すべての方程式は微分可能であることに注意してください。 これにより、勾配降下アルゴリズムを使用して空間変換器を簡単に最適化できます。

## 2.2 残差特徴抽出器
畳み込み層の可能性を十分に活用し、強力な特徴エンコーダーを構築するために、画像ベースの特徴を抽出するために残差畳み込みブロックを使用し、順次特徴間の長距離依存性のエンコードにLong Short-Term Memory（LSTM）[16]を使用します。   
畳み込みニューラルネットワークから出力される特徴マップは空間領域にあり、Cs×Hs×Wsの次元を持ち、Cs、Hs、Wsはそれぞれ特徴マップのチャネル、高さ、幅を示します。
この3次元特徴マップを、幅に沿ってそれぞれがCs×Hsの次元を持つWs 2Dスライスにカットし、各スライスをベクトル<img src="https://latex.codecogs.com/gif.latex?s^{\rightarrow&space;}_{t}"/>
に再マッピングすることにより、順次特徴に変換します。
<img src="https://latex.codecogs.com/gif.latex?t&space;=&space;[1,&space;2,...,W_{s}]"/>
![figure3](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/figure_3.png)   
`Figure 3:空間変換器の構造、プレーンと残差畳み込みブロック。(a)空間変換器 (b)左側は単純な畳み込みブロックです。 右側は残差畳み込みブロックです。`

**残差畳み込みブロック**
エンコーダで使用される残差ブロックには、2つの畳み込み層、2つのReLU [28]アクティベーション、および2番目の畳み込み層の入力と出力間のショートカット接続が含まれます（図3（b）を参照）。
xがブロックへの入力を示し、H(x)は近似したい複雑な関数です。
単純な畳み込みブロックは、畳み込み層の適切なパラメーター(Wpb)を見つけて、H(x)を直接近似すること、つまり、   
![formula3](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_3.png)   

一方、特別なショートカット接続を使用した残差畳み込みブロックは、畳み込み層の適切なパラメーター（Wrb）を見つけて、残差関数H(x)-xを近似することを目標としています。
![formula4](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_4.png)

両方のブロックはH(x)を近似できる必要がありますが、最適化の容易さは異なります。 より単純な畳み込みブロックを追加することによる劣化の問題1を回避するために、STAR-Netは、残差畳み込みブロックを基本コンポーネントとして使用して、18層の畳み込みを備えた非常に深い特徴抽出器を構築します。

**LSTM**
Long Short-Term Memory（LSTM）は、順次特徴入力の長期的な依存関係を学習できる一種の反復レイヤーです。 LSTMの基本コンポーネントはメモリブロックです。 各メモリブロックは、それぞれメモリセルc、入力ゲートi、忘却ゲートf、出力ゲートoで構成され、W項が重みを表すように定式化できます(たとえば、Wiは入力ゲートの重み)。<img src="https://latex.codecogs.com/gif.latex?b^{\rightarrow}" />はバイアス(例:biは入力ゲートのバイアス)、hは隠れ状態、σはロジスティックシグモイド関数です。 この作業では、メモリブロックを順方向と逆方向の両方から使用して、<img src="https://latex.codecogs.com/gif.latex?h^{\rightarrow}_{t}(t=1,2,...,W_{s})" />を計算する1つのBidirectional-LSTMレイヤー[11]を使用します(Figure 2のBLSTM部分を参照)。
![formula5](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_5.png)

## 2.3 コネクショニストの時間的分類
CTCの特徴的な特性の1つは、デコードのために学習するパラメーターがないことです。 これは、デコーダーをシンプルに保つことにより、識別可能な順次特徴を抽出する際の重要性を強調するという目標に対応しています。
Lがタスクの36クラス（26文字と10桁）の大文字と小文字を区別しない文字のセットを示し、
<img src="https://latex.codecogs.com/gif.latex?L'&space;=&space;L\cup&space;\{blank\}" />
であるとします。 エンコーダーの最後のステップで、softmaxレイヤーを採用して、順次特徴
<img src="https://latex.codecogs.com/gif.latex?s^{\rightarrow}_{t}" />
で条件付けられた確率マップ
<img src="https://latex.codecogs.com/gif.latex?y&space;=&space;\{y^{\rightarrow&space;1},...,y^{\rightarrow&space;{W_{s}}}\}" />
を出力します。 各<img src="https://latex.codecogs.com/gif.latex?y^{\rightarrow&space;t}" />はL'の確率分布であり、
<img src="https://latex.codecogs.com/gif.latex?y^{\rightarrow&space;t}_{m}" />
は時刻tでラベルmを観測する確率を表します。
長さWsの特定のシーケンスπの確率は、<img src="https://latex.codecogs.com/gif.latex?p(\pi)&space;=&space;\prod^{W_{s}}_{t=1}y^{\rightarrow&space;t}_{\pi_{t}}" />として定義されます。 [13]のように、
map-to-oneマップBを定義します。これは、繰り返されるラベルを削除してから、すべての空白を削除します
出力シーケンスから（例：B（− − a − bb − d − c）= abdc）。 長さT（T≤Ws）のラベルlに対して、その確率は次のように定式化できます。
![formula6](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_6.png)

ここで、<img src="https://latex.codecogs.com/gif.latex?\beta^{-1}(l)" />は、Bによってlにマッピングされる長さWsのシーケンスのセットを示します。CTCの目的関数<img src="https://latex.codecogs.com/gif.latex?O_{ctc}" />は、式1の負の対数尤度の合計として定義されます。

![formula7](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/STAR-Net/formula_7.png)
特定のラベル付けに対応するシーケンスの数が指数関数的に増加するため
Wsでは、Forward-Backwardアルゴリズム（[12]を参照）という名前の動的プログラミングが使用されます
最終的なCTCレイヤーをトレーニングするときに、<img src="https://latex.codecogs.com/gif.latex?O_{ctc}" />とその偏導関数<img src="https://latex.codecogs.com/gif.latex?\partial&space;O_{ctc}/\partial_{y^{\rightarrow&space;t}_{\pi_{t}}}" />を効率的に計算します。
ラベルのシーケンスを予測する段階では、最も高いラベルを選択するだけです。
各タイムステップで確率を計算してから、Bを出力パス全体に適用します。

## 3 実験
このセクションでは、次の5つの公開ベンチマークでシーンテキスト認識に関するSTAR-Netのパフォーマンスを評価します。
- **ICDAR-2003**
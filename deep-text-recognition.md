# dee-text-recognition
論文 : https://arxiv.org/pdf/1904.01906.pdf

# シーンテキスト認識モデルの比較、データセットおよびモデル分析では、何が間違っているか?
eonghun Baek1 Geewook Kim2 Junyeop Lee1 Sungrae Park1 Dongyoon Han1 Sangdoo Yun1 Seong Joon Oh1 Hwalsuk Lee1∗ 1Clova AI Research, NAVER/LINE Corp. 2Kyoto University  
{jh.baek,junyeop.lee,sungrae.park,dongyoon.han,sangdoo.yun,hwalsuk.lee}@navercorp.com  
geewook@sys.i.kyoto-u.ac.jp coallaoh@linecorp.com

## 要約
近年、STR(シーンテキスト認識)モデルに関する新たな提案が多数導入されており、それぞれの主張が技術の境界線を押し上げてきたが、学習や評価のデータセットの選択肢が一貫していないため、全体的で公正な比較はほとんど得られておらず、本稿ではこの問題点を3つの主要な貢献で取り上げている。
まず、学習と評価のデータセットの不整合性と、不整合によるパフォーマンスギャップの結果を検証する。次に、既存のSTRモデルの大半に当てはまる、統一された4段階のSTRフレームワークを導入する。
このフレームワークを利用することにより、以前に提案されたSTRモジュールの広範な評価や、これまでにないモジュールの組み合わせの発見が可能となり、第3に、一貫した訓練・評価データセットの下で、モジュールごとの性能への貢献度を、正確性、スピード、メモリ需要の観点から分析することにより、現在の比較における障害を解消し、既存のモジュールの性能利得を理解することが可能となり、我々のコードは、公に利用可能となる*1。

## 1.はじめに
シーンテキスト認識(STR)と呼ばれる自然のシーンでテキストを読み取ることは、幅広い産業用途において重要な課題であり、光学特性認識(OCR)システムの成熟により、きれいなドキュメントにうまく適用されてきたが、現実の世界では多様なテキストの外観が存在し、これらのシーンが捕捉される条件が不完全であるため、ほとんどの伝統的なOCR方法はSTRタスクにおいて効果的ではなかった。
これらの課題に対処するために、従来の研究[23,24,15,17,26,28,4,16,5,2,3,18]は、各段階が特定の課題に対処する深い神経ネットワークである多段階パイプラインを提案している。例えば、Shiら[23]は、所与の入力における様々な数の文字に対処するために反復神経ネットワークを使用することを提案し、コネクションスト時間分類損失[6]は文字数を識別するために提案している。Shiら[24]は、入力を直線テキスト画像に正規化し、曲線テキストを処理する下流モジュールの表現負荷を低減する変換モジュールを提案している。

しかしながら、新しく提案されたモジュールが、異なる評価・試験環境を生み出し、報告された数字を額面で比較することが困難になっている論文もあることから(表1)、1)トレーニングデータセット、2)評価データセットは、様々な方法の間でも異なることが観察された。例えば、異なる著作物は、IC13データセットの異なるサブセットをその評価セットの一部として使用しており、15%以上の性能格差を引き起こす可能性があり、このような相違は、異なるモデル間の性能の公正な比較を妨げる。

本稿では、STR論文で一般的に使用されている全てのトレーニング・評価データセットを分析し、STRデータセットの不整合性とその原因を明らかにする。例として、IC03データセットで7例、IC13データセットで158例の欠落例を発見した。これまでのSTRデータセットの不整合性が、表1に示されているように、矛盾する結果を引き起こすことを示した。次に、STRモデルを、4つの異なる連続した操作ステージ、すなわち、変換(トランス)、特徴抽出(Feat)、シーケンスモデリング(Seq.)、および予測(Pred.)に分割する。このフレームワークは、既存の方法だけでなく、モジュール単位での貢献の広範な分析を提供する。最後に、我々は、統一された実験設定の下で、モジュール単位での貢献度、速度、およびメモリ要求の点で、モジュール単位での寄与を研究する。本研究では、個々のモジュールの貢献度をより厳密に評価し、以前に見過ごされていたモジュールの組み合わせを提案し、さらに、STRに残っている課題を特定するために、ベンチマークデータセット上の失敗事例を分析した。  
![Table_1](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/deep_text_recognition/table_1.png)

## 2.STRのデータセット事項
本節では、これまでの研究で用いられてきた様々な訓練・評価データセットを検討し、その不均衡を解明することにより、それぞれのデータセットの構築・構築における作業の違いを明らかにするとともに、パフォーマンスの一致性の違いによるバイアスを検討する(Table1)。データセットの不整合によるパフォーマンスギャップは、第4節で実験・考察する。

## 2.1.訓練用の合成データセット
__MJSynth(MJ)[11]__ はSTR用に設計された非合成データセットであり、8.9Mのワードボックス画像を含む。ワードボックス生成プロセスは、1)フォント描画、2)境界およびシャドウ描画、3)背景色、4)フォント、境界、背景の構成、5)投影歪みの適用、6)実世界画像とのブレンド、7)ノイズの追加、などである。図1aはMJSynthの例である。

__SynthText(ST)[8]__ は、元々シーンテキスト検出のために設計されたもう一つの合成データセットであり、シーン画像上にワードが描画される例を図1bに示す。SynthTextはシーンテキスト検出タスクのために設計されているが、ワードボックスを切り取ってSTRにも使用されている。SynthTextは、ワードボックスを切り取って英数字以外の文字のためにフィルター処理された後、5.5Mのトレーニングデータを有する。

前の研究では、MJ、ST、その他の情報源の多様な組み合わせが用いられていることに注意してほしい(表1)。これらの不整合は、改善が提案されたモジュールの寄与によるものか、より良い又はより大きな訓練データの寄与によるものか、疑問を呈する。我々の§4.2の実験では、訓練データセットが最終的なパフォーマンスにベンチマークに与える影響を説明している。さらに、将来のSTR研究では、使用された訓練データセットを明確に示し、同じ訓練セットを用いたモデルを比較することが提案されている。   
![Figure_1](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/deep_text_recognition/figure_1.png)
![Figure_2](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/deep_text_recognition/figure_2.png)

## 2.2.評価のための実世界のデータセット
7つの実世界STRデータセットが訓練されたSTRモデルを評価するために広く用いられてきたが、いくつかのベンチマークデータセットでは、評価のための先行研究(表1)において、異なるサブセットが使用されていた可能性があり、これらのサブセットの差は、一貫性のない比較をもたらす。
本稿では、データセットをレギュラーデータセットとイレギュラーデータセットに分類し、テキストの難易度や幾何レイアウトに応じて「レギュラーデータセット」と「イレギュラーデータセット」(25, 30, 5)を区別して紹介する。まず、レギュラーデータセットには、文字間隔が均等に並んだ文字が横に並んだテキスト画像が含まれており、STRのケースとしては比較的容易である。

__IIT5K-Words(IIIT)[21]__ は、Googleの画像検索で、「看板」、「看板」、「家屋番号」、「住宅ネームプレート」、「ムービーポスター」など、テキスト画像を返す可能性の高いクエリワードを検索し、2,000枚のトレーニング画像と3,000枚の評価画像で構成されています。

__Street View Text(SVT)[29]__ には、Google Street Viewから収集した屋外のストリートイメージが含まれていますが、これらのイメージの中には、ノイズ、ぼやけ、または低解像度のものもあります。SVTは、トレーニング用の257イメージと評価用の647イメージから構成されています。

__ICDAR2003(IC03)[20]__ は、カメラで撮影されたシーンテキストを読み取るための堅牢な読取りコンテストで、1,156枚の画像と1,110枚の画像を含み、短すぎる単語(3文字未満)または英数字以外の文字を含む単語をすべて無視することにより、1,110枚の画像を867枚に減らすことができました。しかし、研究者らは、860枚と867枚の画像を含む2種類のデータセットを評価に使用しています。860枚の画像データセットは867枚のデータセットと比較して7枚の単語ボックスが欠落しています。省略された単語ボックスは、補足資料に記載されています。

__ICDAR2013(IC13)[14]__ は、ICDAR 2013 Robust Readingコンクールのために作成されたもので、トレーニング用の画像848枚と評価用の画像1,095枚からなり、英数字以外の文字で切り捨てることで1,015枚の画像が得られます。また、857枚と1,015枚の画像が評価用に使用されています。857枚の画像セットは、3文字より短い単語が切り捨てられた1,015枚の部分集合です。

第二に、イレギュラーなデータセットは、典型的には、曲線状および任意に回転または歪曲されたテキスト[25、30、5]のような、STRのためのより硬いコーナーケースを含む:

__ICDAR2015(IC15)[13]__ は、トレーニング用画像4,468枚、評価用画像2,077枚で構成されており、グーグルグラスが着用者の自然な動きの中で撮影した画像で、ノイズ、ぼやけ、回転するものも多く、解像度も低いものもあります。また、1,811枚と2,077枚の評価用画像を使用しています。従来の論文[4,2]は、1,811枚の画像のみを使用し、非英数字文字画像や非常に回転、斜視、湾曲した画像も評価用に使用しています。また、廃棄された単語ボックスの一部は、補足資料に記載されています。

__SVT Perspective(SP)[22]__ は、Google Street Viewから収集され、645枚の評価画像が含まれていますが、多くの画像は、前頭部以外の視点が多いため、透視投影像を含んでいます。

__CUTE80(CT)[23]__ は自然界のシーンから収集され、288枚の切り取られた画像を含んで評価されているが、その多くは曲線状のテキスト画像である。

なお、表1では、従来のモデルを異なるベンチマークデータセットで評価した重要な問題点を示している。具体的には、IC03、IC13、IC15の各ベンチマークについて評価が行われているが、IC03では、先行パフォーマンスと比較すると、7例で0.8%のパフォーマンスギャップが生じる可能性があり、IC13、IC15の場合は、事例数のギャップがIC03よりもさらに大きくなる。

## 3.STRフレームワーク分析
ここでは、独自に提案したSTRモデルの共通性から導き出された4つのステージからなるシーンテキスト認識(STR)フレームワークを紹介し、その後、各ステージのモジュールオプションについて説明します。   
STRは、コンピュータの視覚タスク(例:オブジェクト検出)やシーケンス予測タスクに似ているため、STNとRNNを組み合わせた最初の応用で、入力テキスト画像からCNNの特徴を抽出し、RNNを用いて再度強固なシーケンス予測を行うものであり、CRNNの後に、任意のテキスト幾何学的形状を改善するために提案されている。例えば、テキスト画像を正規化するための変形モジュール(25,18,17)が提案されている。また、複雑なテキスト画像を高次元で処理するために、改良されたCNN特徴抽出器(例:フォントスタイルやクラッタ化されたバックグラウンド)が組み込まれている[16,28,4]。また、推論時間に関心を持つようになったため、RNNステージ[3]を省略する方法もあり、文字列予測を改善するために、アテンション・ベースの復号器が提案されている[16,25]。

既存のSTRモデルから導かれた4つの段階は以下のとおりである:   
(1) 変換(Transformation)は、下流の段階を容易にするために、空間変圧器ネットワーク(STN[12])を用いて入力テキスト画像を正規化する。   
(2) Feature Extraction (at) は、入力画像を文字認識に関連する属性に焦点を当てた表現にマッピングし、フォント、色、サイズ、背景などの無関係な特徴を抑制します。   
(3) シーケンスモデリング(シーク)は、次のステージの文字列内のコンテキスト情報をキャプチャし、各文字を独立に予測するのではなく、より堅牢に予測します。   
(4) 予測(予測)画像の識別された特徴から出力文字列を推定します。

概要はfigure3のとおりであり、本稿で用いた全てのアーキテクチャは補足資料に記載されている。   
![Figure_3](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/deep_text_recognition/figure_3.png)

## 3.1.変換のステージ
このステージのモジュールは、入力画像Xを正規化画像X̃に変換します。自然のシーンのテキスト画像は、曲線や傾斜したテキストで示されるように多様な形状になっています。そのような入力画像が変化しない場合には、その形状に関して不変の表現を習得する必要があります。このような負荷、薄板スプライン(TPS)変換を低減するために、テキストライン[25、18]の多様なアスペクト比に柔軟性をもって適用されています。TPSは、一連の基準点の間のスプライン補間をスムーズに利用します。より正確には、TPSは、上下のエンベローピングポイントで複数の基準点(図3の緑+''マーク)を見つけ、文字領域を所定の矩形に正規化します。我々のフレームは、TPSの選択または非選択を可能にします。

## 3.2.特徴抽出ステージ
この段階では、CNNが入力画像(XまたはX ̃)を要約し、出力視覚特性pV={vi},i = 1,....,I(Iはフィーチャーマップ内の列数)を出力し、結果として得られるフィーチャーマップの各列に、フィーチャーエクストラクタによるフィーチャーマップは、入力画像の水平線に沿って対応する識別可能な受容場を有し、各受容場の文字を推定するために使用される。   
本稿では、VGG[26]、RCNN[16]、ResNet[10]の3つのアーキテクチャを研究する。VGGは、従来STRの特徴抽出器として用いられていたものである。VGGは、複数のコンボリューション層と、それに続くいくつかの完全に接続された層[26]から構成されている。RCNNは、文字形状[16,28]に応じてその受容野を再帰的に調節するために適用されるCNNの変形であり、ResNetは、比較的深いCNNのトレーニングを容易にする。

## 3.3.シーケンスモデリングステージ
特徴抽出ステージから抽出された特徴Vの一連の特徴となるように再構成されている。すなわち、フィーチャーマップvi ∈ Vの各列は、シーケンスのフレームとして使用される。しかし、このシーケンスは、コンテキスト情報の欠如に苦しむ可能性がある。従って、以前の研究では、特徴抽出ステージ[24、25、4]後に、より良いシーケンスH = Seq.(V)を作るために、二方向性LSTM(BiLSTM)を使用している。

## 3.4.予測ステージ
この段階では、入力Hから文字列(すなわち、Y = y1,y2,....)を予測し、これまでの作業をまとめることにより、(1)コネクションリスト時間分類(CTC)[6]と(2)注意に基づくシーケンス予測(Attn)[25,4]の2つの選択肢があります。CTCでは、一定数の特徴が与えられているにもかかわらず、シーケンスが固定されていない数のシーケンスを予測することができます。CTCの主な方法は、各列の文字を予測することと、反復文字と空白[6,24]を削除することにより文字列全体を非固定ストリームに変更することです。一方、Attnは入力シーケンス内の情報の流れを自動的に捉えて出力シーケンス[1]を予測し、出力クラス依存性を表す文字レベル言語モデルを学習することができます。

## 4.実験及び分析	
本節では、§3の4段階の枠組みから考えられるSTRモジュールの組合せ(合計2×3×2×2= 24)の評価・分析を行い、いずれも§2に列挙されているデータセットから構成される共通の訓練・評価データセットの下で評価した。

## 4.1.実施内容
第2章で述べたように、訓練と評価のデータセットはSTRモデルの測定された性能に大きく影響する。公正な比較を行うために、STRモデルの選択を固定した。我々は訓練データとして、MJSynth 8.9MとSynthText 5.5M(合計14.4M)を用いた。我々は、減衰率をρ=0.95と設定したAdaDelta[31]最適化器を採用した。トレーニングバッチサイズは192、反復回数は300 Kである。すべてのパラメータは、He's method[9]で初期化されている。我々は、トレーニングセットIC13、ICIIT、SVTの組合せをバリデーションデータとして使用し、2000のトレーニングステップのたびにモデルを検証し、このセットで最も高い精度でモデルを選択した。なお、IC13の評価データセットに重複したものがあるため、バリデーションセットにはIC03トレインデータが含まれておらず、重複したシーン画像の総数は34であり、215のワードボックスが含まれている。   
本稿では、精度、時間、記憶の観点からSTRの組み合わせを徹底的に分析する。正確には、ベンチマークのすべてのサブセットを含む9つの実世界評価データセット上の1画像当たりの単語予測の成功率を測定する。また、統合評価データセット(合計8,539個の画像)から3,000個、IIITから3,000個、IC03から867個、IC13から1015個、IC15から2,077個、SPから645個、CTから288個のデータ。われわれはアルファベットと数字のみで評価する。STRの組み合わせごとに、異なる初期化無作為化シードを用いて5回の試験を実施し、その精度を平均した。速度評価のために、同一の計算環境下のテキストを認識するための1画像当たりの平均クロック時間(ミリ秒単位)を測定する。以下に詳述する。記憶評価のために、STRパイプライン全体における訓練可能な浮動小数点パラメータの数をカウントする。   
環境:公平なスピード比較のために、我々の評価はすべて同じ環境で行われます:Intel Xeon(R) E5-2630 v4 2.20GHz CPU、NVIDIA TESLA P40 GPU、およびRAM 252GBです。すべての実験はNAVER Smart Machine Learning(NSML)プラットフォーム[15]で形成されます。

## 4.2.トレーニングデータセットの分析
我々は、異なるグループのトレーニングデータセットをベンチマークに使用することの影響を調査した。第2.1項で述べたように、以前の研究では様々な種類のトレーニングデータセットを使用し、改善へのモデルの寄与に関して不確実性を残した。この問題を解くために、我々は、トレーニングデータセットの異なる設定で§4.3からの最良のモデルの精度を調べた。我々は、MJSynthのみを使用することにより、80.0%、75.6%の合計精度を得た。両方を使用することにより、MJSynthとSynthTextの組み合わせは、MJSynthとSynthTextの個々の用途よりも4.1%以上精度を改善した。この研究からの教訓は、異なるトレーニングデータセットを使用したパフォーマンス結果は比類のないものであり、このような比較は、モデルの寄与を証明することができず、そのため、我々は、特に言及しない限り、同じトレーニングデータセットを使用した。　　　
興味深いことに、MJSynth(1.8M)の20%とSynthText(1.1M)の20%を合わせると81.3%の精度(SynthTextの約2.9Mの約半分)が得られ、MJSynthやSynthTextの約2.3%の精度が得られます。MJSynthやSynthTextは、歪みやぼかしなどさまざまな選択肢を用いて作成されたため、特性が異なります。この結果から、訓練データの多様性は訓練例の数よりも重要であり、異なる訓練データセットを使用することの効果は単に結論を出すよりも複雑であることが分かりました。

## 4.3.モジュールの組み合わせのトレードオフの分析
ここでは、さまざまなモジュールの組み合わせで示されている精度-スピード,精度-メモリのトレードオフに焦点を当てています。補足資料では、すべての24の組み合わせのトレードオフプロットについて、図4を参照してください。前述の6つのSTRモデル(図4のスター)を含めて、図4を参照してください。精度・タイム・トレードオフの点では、RosettaとSTAR-netはフロンティア上にあり、他の4つの先行モデルはフロンティア内にあります。精度-メモリ,トレードオフの点では、R2AMはフロンティア上にあり、他の5つの前述のモデルはフロンティア内にあります。   
![Figure_4](https://github.com/inouetaka/ML_Paper/blob/master/Paper_images/deep_text_recognition/figure_4.png)    
Figure4:STRモジュールの組合せによって示されるトレードオフの2つのタイプ。スターズは、以前に提案されたモデルと円形のドットは、我々のフレームワークによって評価された新しいモジュールの組合せを表し、赤の実線は、組合せの間に見られるトレードオフフロンティアを表し、それぞれのプロットの下の表は、モジュールの組合せとそのトレードオフフロンティア上の性能を表し、太字は、組合せの直前から変更されたモジュールを表し、それらのモジュールは、追加された時間またはメモリコストを最小化しつつ、前の組合せより性能を改善する。

## トレードオフフロンティアに沿った組み合わせの分析
Figure4aに示されるように、T1は、変換または連続モジュールを含まないことにより、最小時間を必要とする。T1からT5に移行すると、ResNet、BiLSTM、TPS、Attnの順に以下のモジュールが導入されます(太字)。T1からT5になると、一つのモジュールが一度に変わります。我々のフレームワークでは、アプリケーションのシナリオに応じて、パフォーマンスのトレードオフが最も小さい手法をスムーズにシフトさせ、STRモデル全体の複雑性を順次高め、計算効率のコストで性能を向上させています。ResNet、BiLSTM、TPSは、相対的に緩やかな全体的なスローダウン(1.3ms→10.9ms)を導入し、精度を大幅に向上させます(69.5%→82.9%)一方、最終的な変更では、高効率(27.6 ms)で精度を1.1%向上させるに過ぎません。

表4bに示された精度-メモリのトレードオフに関しては、P1はメモリ消費量が最も少ないモデルであり、P1~P5はメモリと精度のトレードオフが生じる。精度のトレードオフと同様に、P5の各ステップでは、Attn、TPS、BiLSTM、ResNetの各ステップで単一のモジュールシフトが観察されます。これらのモジュールは、メモリコストでの精度を順次向上させます。P1-P4のRCNNは、より軽く、良好なメモリトレードオフが得られます。RCNNは、繰り返し適用される少数の独特のCNN層を必要とします。我々は、変換、順次、および予測モジュールは、メモリ消費に有意に寄与していません。これらのモジュールは、全体的に軽量であるが、精度の向上(75.4%→82.3%)を提供します。一方、最終的には、増加したメモリ消費のコストで、ResNetは、1.7%の精度向上をもたらします(7.2Mから49.6Mの浮動小数点パラメータ)。したがって、メモリー消費を心配する場合は、特殊な変換モジュール、順次モジュール、および予測モジュールを比較的自由に選択することができるが、ResNetのような重い特徴抽出器の使用は控えるべきである。

## スピードとメモリのための最も重要なモジュール
本稿では、Figure4の散布図をモジュールの選択に応じてカラーコーディングすることにより、速度とメモリへのモジュールごとの影響を明らかにし、カラーコーディングしたプロットのフルセットを補足資料に示したが、ここでは、予測モジュールと特徴抽出モジュールという最も重要なモジュールを用いた散布図をそれぞれ図5に示す。

予測モジュールと特徴モジュールには明確な組み合わせのクラスターがありますが、精度-スピードのトレードオフでは、CTCクラスターとAttnクラスター(Attnを追加することで全体のSTRモデルが大幅に遅くなる)を特定します。一方、精度-メモリ,トレードオフでは、特徴量抽出がメモリに最も大きく寄与することが分かります。各基準で最も重要なモジュールが異なることを認識することが重要です。従って、異なるアプリケーション・シナリオと制約のもとでは、実務者は、それぞれのニーズに応じて、最適なトレードオフのために、異なるモジュールの組み合わせを検討すべき。

## 4.4.モジュール解析
ここでは、各モジュールの精度、スピード、メモリ需要の観点からモジュールごとの性能を分析し、Table2のモジュールを含めて平均化する。各段階でモジュールをアップグレードするには、追加のリソース、時間、またはメモリが必要であるが、パフォーマンスの改善が必要であることを示している。この表は、精度向上と時間利用の比較において、ResNet、BiLSTM、TPS、およびAttnのシーケンスが、None-VGG-None-CTCのベースコンビネーションからのモジュールの最も効率的なアップグレードオーダーであることを示している。この順序は、精度-時間フロンティア(T1→T5)の組み合わせと同じであるのに対し、精度-メモリの観点からは、精度-メモリフロンティア(P1→P5)の順序のように、モジュールの最も効率的なアップグレード順序としてRCNN、Attn、TPS、BiLSTM、ResNetが見出されます。興味深いことに、モジュールの効率的な順序は、メモリのそれとは逆であり、また、モジュールの特性は、フロンティアモジュールの変化の順序と同じであり、これは、各モジュールがすべての組み合わせにおいて同様の性能に寄与することを示しています。

__Quality Analysis__ 各モジュールは、§3に記載されているように、特定のモジュールがアップグレードされたときにのみ正しく認識されるサンプルを示しています(例:VGGからResNetバックボーンへ)。各行は、アップグレード前にモジュールのアップグレードを示しますが、アップグレード後には認識されません。TPS変換は、標準化されたビューにノーマライズされます。予測された結果は、特に店頭サインのパースペクティブ・ロゴの「POLICE」と「AIRWAYS」で劇的な改善を示します。高度な特徴量抽出、ResNetはより良い表現力をもたらし、バックグラウンド・クラッター「YMCA」、「CITYARTS」及び目に見えないフォント(「NEUMOS」)で改善されます。BiLSTMは受信フィールドを調整することにより、より良いコンテキストモデリングをもたらす。これは、「EXIT」の末尾の「I」、「C」を無視することができる。暗黙の文字レベルのモデリングを含むアテンションは、「HOUSE」の「a」、「t」、「S」のような、実世界のアプリケーションにおけるモジュールの寄与ポイントを示す。

## 4.5.不具合事例分析
STRモデルの共通性から導き出されたフレームワークと、これまで提案されてきたSTRモデルとの競争力のある最良のモデルから、提示された失敗事例は、分野全体の共通課題であり、我々の分析が、これらの課題への対応を検討するために、STRにおける将来の作業を刺激することを期待する。
ベンチマークデータセット(§2)の8,539例のうち644例(7.5%)は、検討した24モデルのいずれにおいても正しく認識されておらず、図6に示すように、6つの一般的な失敗事例が見つかったが、以下では、事例の課題と今後の研究の方向性について考察する。

__書体フォント:__ 「コカ・コーラ」や「カフェ」などの路上の店名などのブランドのフォントスタイルは依然として課題が残っており、多様なキャラクターを表現するためには、一般的な視覚的特徴を備えた新規の特徴抽出器が必要であるほか、トレーニングデータセットのフォントスタイルに合わせすぎる可能性があるため、正規化することも考えられる。

__垂直テキスト:__ 現在のSTRモデルのほとんどは、ホリゾンタルのテキスト画像を想定しているため、構造的には垂直テキストを扱うことができないが、一部のSTRモデル[30, 5]は垂直インフォーメーションを利用しているが、垂直テキストは明らかにコーブ化されているわけではない。垂直テキストを扱うためには、さらなる研究が必要である。

__特殊文字:__ 現在のベンチマークは特殊文字を避けていないため、既存の著作物はトレーニング中にそれらを除外し、失敗予測をもたらし、それらを英数字として扱うモデルを誤解させ、特殊文字を用いたトレーニングを提案した結果、IITの精度は87.9%から90.3%に向上しました。

__重度の閉塞:__ 現在の方法では、閉塞を克服するための文脈情報を広範囲に網羅することはできないが、今後の研究では、文脈を最大限に活用するための優れた言語モデルが検討されるであろう。

__低解像度:__ 既存のモデルでは低解像度のケースを明示的に扱わず、画像ピラミッドまたは超解像モジュールは性能を向上させる可能性がある。

__ラベルノイズ:__ 不具合事例の中に雑音(不正)のあるラベルを発見し、ベンチマークの全例を調べて騒音のあるラベルの比率を確認した。ベンチマークのすべてのデータセットに雑音のあるラベルがあり、特殊文字を考慮せずに誤ったラベルの比率は1.3%、特殊文字を考慮した誤ったラベルは6.1%、症例感度を考慮した誤ったラベルは24.1%であった。

我々は、全ての失敗事例を、我々のGithubリポジトリで利用可能にし、それらがSTR問題のコーナーケースに関するさらなる研究を刺激することを期待する。

## 5.結論
STR(シーンテキスト認識)モデルが大きく進歩する一方で、一貫性のないベンチマークと比較され、提案されたモジュールがSTRベースラインモデルをどのように改善するかを判断することが難しくなっています。本研究では、これまでの一貫性のない実験設定の下で阻害されていた既存のSTRモデルの貢献を分析するため、主要なSTR手法間で共通のフレームワークを導入し、7つのベンチマーク評価データセットと2つのトレーニングデータセット(MJとST)の一貫したデータセットを導入しました。主要なSTR手法間で公正な比較を行い、どのモジュールが最も正確で、スピード、サイズの向上をもたらすかを分析しました。また、STRの典型的な課題や残りの失敗事例についても、モジュールごとに詳細な分析を行いました。

## 謝辞
著者らは、Jaeheung Surhとの有益な議論に感謝したい。

## 参考文献
[1] Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly learning to align and translate. In ICLR, 2015. 5, 13

[2] Fan Bai, Zhanzhan Cheng, Yi Niu, Shiliang Pu, and Shuigeng Zhou. Edit probability for scene text recognition. In CVPR, 2018. 1, 2, 3, 10, 13

[3] Fedor Borisyuk, Albert Gordo, and Viswanath Sivakumar. Rosetta: Large scale system for text detection and recognition in images. In KDD, pages 71–79, 2018. 1, 2, 4

[4] Zhanzhan Cheng, Fan Bai, Yunlu Xu, Gang Zheng, Shiliang Pu, and Shuigeng Zhou. Focusing attention: Towards accurate text recognition in natural images. In ICCV, pages 5086–5094, 2017. 1, 2, 3, 4, 5, 10, 11, 12, 13

[5] ZhanzhanCheng,YangliuXu,FanBai,YiNiu,ShiliangPu, and Shuigeng Zhou. Aon: Towards arbitrarily-oriented text recognition. In CVPR, pages 5571–5579, 2018. 1, 2, 3, 8, 13

[6] Alex Graves, Santiago Ferna ́ndez, Faustino Gomez, and Ju ̈rgen Schmidhuber. Connectionist temporal classification: labelling unsegmented sequence data with recurrent neural networks. In ICML, pages 369–376, 2006. 1, 5, 13

[7] Alex Graves, Marcus Liwicki, Santiago Ferna ́ndez, Roman Bertolami, Horst Bunke, and Ju ̈rgen Schmidhuber. A novel connectionist system for unconstrained handwriting recognition. In TPAMI, volume 31, pages 855–868. IEEE Computer Society, 2009. 12

[8] Ankush Gupta, Andrea Vedaldi, and Andrew Zisserman. Synthetic data for text localisation in natural images. In CVPR, 2016. 2

[9] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Delving deep into rectifiers: Surpassing human-level performance on imagenet classification. In ICCV, pages 1026-1034, 2015. 5

[10] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In CVPR, pages 770–778, 2016. 4, 12

[11] Max Jaderberg, Karen Simonyan, Andrea Vedaldi, and Andrew Zisserman. Synthetic data and artificial neural networks for natural scene text recognition. In Workshop on Deep Learning, NIPS, 2014. 2

[12] Max Jaderberg, Karen Simonyan, Andrew Zisserman, et al. Spatial transformer networks. In NIPS, pages 2017–2025, 2015. 4

[13] Dimosthenis Karatzas, Lluis Gomez-Bigorda, Anguelos Nicolaou, Suman Ghosh, Andrew Bagdanov, Masakazu Iwamura, Jiri Matas, Lukas Neumann, Vijay Ramaseshan Chandrasekhar, Shijian Lu, et al. Icdar 2015 competition on robust reading. In ICDAR, pages 1156–1160, 2015. 3

[14] Dimosthenis Karatzas, Faisal Shafait, Seiichi Uchida, Masakazu Iwamura, Lluis Gomez i Bigorda, Sergi Robles Mestre, Joan Mas, David Fernandez Mota, Jon Almazan Almazan, and Lluis Pere De Las Heras. Icdar 2013 robust read- ing competition. In ICDAR, pages 1484–1493, 2013. 3

[15] Hanjoo Kim, Minkyu Kim, Dongjoo Seo, Jinwoong Kim, Heungseok Park, Soeun Park, Hyunwoo Jo, KyungHyun Kim, Youngil Yang, Youngkwan Kim, et al. Nsml: Meet the mlaas platform with a real-world case study. arXiv:1810.09957, 2018. 5

[16] Chen-Yu Lee and Simon Osindero. Recursive recurrent nets with attention modeling for ocr in the wild. In CVPR, pages 2231–2239, 2016. 1, 2, 4

[17] Wei Liu, Chaofeng Chen, and Kwan-Yee K Wong. Char-net: A character-aware neural network for distorted scene
text recognition. In AAAI, 2018. 1, 2, 4

[18] WeiLiu,ChaofengChen,Kwan-YeeKWong,ZhizhongSu, and Junyu Han. Star-net: A spatial attention residue network for scene text recognition. In BMVC, volume 2, 2016. 1, 2, 4, 11

[19] Yang Liu, Zhaowen Wang, Hailin Jin, and Ian Wassell. Synthetically supervised feature learning for scene text recognition. In ECCV, 2018. 1, 2

[20] Simon M Lucas, Alex Panaretos, Luis Sosa, Anthony Tang, Shirley Wong, and Robert Young. Icdar 2003 robust reading competitions. In ICDAR, pages 682–687, 2003. 3

[21] AnandMishra,KarteekAlahari,andCVJawahar.Scenetext recognition using higher order language priors. In BMVC, 2012. 3

[22] Trung Quy Phan, Palaiahnakote Shivakumara, Shangxuan Tian, and Chew Lim Tan. Recognizing text with perspective distortion in natural scenes. In ICCV, pages 569–576, 2013. 3

[23] AnharRisnumawan,PalaiahankoteShivakumara,CheeSeng Chan, and Chew Lim Tan. A robust arbitrary text detection system for natural scene images. In ESWA, volume 41, pages 8027–8048. Elsevier, 2014. 3

[24] Baoguang Shi, Xiang Bai, and Cong Yao. An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. In TPAMI, volume 39, pages 2298–2304. IEEE, 2017. 1, 2, 4, 5, 10, 11, 12

[25] Baoguang Shi, Xinggang Wang, Pengyuan Lyu, Cong Yao, and Xiang Bai. Robust scene text recognition with automatic rectification. In CVPR, pages 4168–4176, 2016. 1, 2, 3, 4, 5, 10, 11, 12

[26] Karen Simonyan and Andrew Zisserman. Very deep convo- lutional networks for large-scale image recognition. In ICLR, 2015. 4, 12

[27] Andreas Veit, Tomas Matera, Lukas Neumann, Jiri Matas, and Serge Belongie. Coco-text: Dataset and benchmark for text detection and recognition in natural images. In arXiv:1601.07140, 2016. 10, 18

[28] Jianfeng Wang and Xiaolin Hu. Gated recurrent convolution neural network for ocr. In NIPS, pages 334–343, 2017. 1, 2, 4, 10, 11, 12

[29] Kai Wang, Boris Babenko, and Serge Belongie. End-to-end scene text recognition. In ICCV, pages 1457–1464, 2011. 3

[30] Xiao Yang, Dafang He, Zihan Zhou, Daniel Kifer, and C Lee Giles. Learning to read irregular text with attention mechanisms. In IJCAI, 2017. 1, 2, 3, 8

[31] Matthew D Zeiler. Adadelta: an adaptive learning rate method. In arXiv:1212.5701, 2012. 5
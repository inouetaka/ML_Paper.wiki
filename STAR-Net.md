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


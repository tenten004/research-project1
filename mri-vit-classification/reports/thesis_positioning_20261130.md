# 頭部MRIによる大脳白質病変の患者単位分類

卒業研究発表｜2026年11月30日｜[発表スライド（PowerPoint・発表者ノート付き）](./thesis_presentation_20261130.pptx)・[閲覧用PDF](./thesis_presentation_20261130.pdf)

**研究目的：** 頭部MRIだけを入力とし、同じ患者分割でCNNとVision Transformer（ViT）が大脳白質病変のGrade 0・1・2以上をどの程度判別できるかを評価する。さらに、Grade 1を0とする過小判定を減らしたとき、正しく0だった何人を新たに1と判定するかを、同じ患者で数える。

**結論：** 1,146人の内部検証で、患者単位のMacro-F1はCNN 0.595、ViT 0.612だった。差の95%区間は0をまたぎ、ViTの優位は示せなかった。0と1の判定基準を変えると、両モデルともGrade 1を56人ずつ正せた一方、Grade 0の誤判定はCNNで32人、ViTで40人増えた。変わったのは同じ予測確率に基づく**判断**であり、病変の検出能力ではない。

## 国際研究では何を測っているか

MRIで白質が高信号に見える領域を、国際文献では *white matter hyperintensities*（WMH）と呼ぶ。「どこにどれだけあるか」と「患者をどの重症度に分類するか」は関連するが、正解の与え方も評価単位も違う。以下は、公開された原著の本文・著者抄録・出版社の公開部分で確認した代表例であり、系統的レビューや性能ランキングではない。文献番号はスライドと共通。

| 原著 | 対象・入力・分け方 | 正解と評価：何が分かったか | 本研究との違い |
|---|---|---|---|
| [1] Fazekasら（1987） | 1.5 TのMRIでアルツハイマー病12人、多発梗塞性認知症4人、対照9人を観察 | 脳室周囲と深部白質の高信号を**別々に0～3**で視覚評価した。学習・テスト分割を行うAI研究ではない | 本研究の既存画像ラベルは部位別Fazekas評点と対応づけていない |
| [2] Kuijfら（2019） | T1＋FLAIR、手動マスク付き学習60例・3装置、主催者によるテスト110例・5装置（うち2装置は学習時に未使用） | 病変領域の重なり（Dice）、体積差、個々の病変の検出などで比較。未知の装置への頑健性は手法間で異なった | 正解は病変の位置。病変単位F1は患者の3クラスMacro-F1ではない |
| [3] Chenら（2025） | FLAIRの臨床MRI 121シリーズ（学習／検証／テスト＝82／20／19）と505シリーズ（355／75／75）。公開チャレンジでも評価 | 3D CNNとSwin Transformer系で**領域抽出**を比較。調整・事前学習を含む条件でTransformer系が領域のDiceや病変単位F1で上回った | 学習条件も出力も異なる。この結果だけで患者単位のViT優位は予測できない |
| [4] Jooら（2022） | 物忘れを訴えた単施設800人。軸位FLAIRから抽出したWMH体積について先の596人で閾値を選び、後の204人で内部評価 | 脳室周囲・深部の高い方を患者の代表Fazekas評点とした。「正常・軽度／中等度・重度」の**二分**で体積閾値の正解率91.7%（187/204） | 正常対軽度の区別はこの91.7%の課題に含まれない。本研究は0と1を別クラスに残す |
| [5] Muら（2024） | 2施設・800人を募集。各人のT2-FLAIRを1,000の小領域に分け、ResNet-18由来の特徴と領域スコアを集約 | 患者のFazekas評点を予測し、テスト正解率0.621。縦断・他シーケンスの解析は高スコア領域の検討で、分類器の入力とは区別する | MRIを部分ごとに処理して患者評点を出す点で近い。本研究はスライスの確率を集約し、0と1の誤りを患者数で追う。施設ごとの学習・テスト内訳は公開部分からは確定しない |
| [6] Jeonら（2025） | 脳梗塞・一過性脳虚血発作を対象とする3データ源の計471人。開発側421人の40%を内部テストとし、別施設50人で外部検証 | FLAIRの病変確率マップから3D CNNで患者のFazekas 0～3を予測。分類モデルの外部での二次重み付きκは0.956 | 順序を考慮した読影者との一致度。患者Macro-F1とは異なる。対象集団・外部検証の有無も違う |
| [7] Jeongら（2026年巻号、2025年オンライン） | 認知機能障害の連続1,974人。分類の学習1,186・調整394・内部テスト394人。さらに外部100人で検証 | MRIの領域抽出と部位別Fazekas分類を組み合わせた。**正常と軽度を統合／中等度／重度**の3分類正解率は、脳室周囲で内部0.88・外部0.68、深部で内部0.87・外部0.75 | 同じ「3分類」でもまとめた側が違う。本研究は上位グレードを2+にまとめ、軽い側の0・1を区別する |

### 本研究の立ち位置

MRIから患者の重症度を自動で評点する試みも、複数画像の情報を一人分にまとめる試みも、すでにある [4–7]。本研究は新しい尺度やネットワークを提案するものではない。**同じ患者・同じ分け方・同じ集約方法**にそろえ、モデルを替えた場合と、モデルを固定して判定基準だけを変えた場合を区別した点に意味がある。とくに、Grade 0と1の境界を動かすと「誰のどの誤りを減らす代わりに、どの誤りが増えるか」を集計できる。Fazekasとの換算、既存手法とのスコアの優劣、臨床で採るべき閾値は、この設計では決められない。

## どの患者で、どう比べたか

- **分割。** 既存1,154人を患者単位で外側5群に分割。評価の1群を除き、残る4群の中からクラス別に約20%の患者を内側検証に取った。FLAIRとT1の軸位スライスを224×224画素にそろえ、CNN（ResNet-18）・ViT（DeiT-small）を各30エポック学習。各分割で内側の画像単位の損失が最小のモデルを選び、外側を1回予測した。同じ患者の別スライスをその患者の評価用モデルの学習・選択に使っていない。
- **主解析。** 各スライスで3クラスの予測確率の最大値を「確信度」とし、患者ごとに上位5枚の確率ベクトルを平均。最大のクラスをその患者の予測とした。教師ラベルは既存の画像グレードを0・1・2+（元の2以上）にまとめたもの。主指標は、各クラスのF1を等しい重みで平均する患者単位Macro-F1。
- **集計対象。** 臨床表と照合できた1,146人（Grade 0：551人、1：442人、2+：153人）で比較した。照合できなかった8人を結果の集計から外したのであって、1,146人で再学習したのではない。臨床変数は入力していない。
- **副次解析。** 主解析で2+とした患者はそのまま。他は、同じ上位5枚の平均確率について `w × p1 > p0` の場合のみ1、同値を含むそれ以外を0とした。重み `w` は各モデル・分割の内側で候補 1、1.25、1.5、2 から患者Macro-F1が最大の値を選び、同点なら小さい値にした。外側の結果で選び直していない。

## 何が分かったか

| 患者単位の指標 | CNN 主解析 | ViT 主解析 | CNN 副次 | ViT 副次 |
|---|---:|---:|---:|---:|
| Macro-F1 | 0.595 | 0.612 | 0.628 | 0.635 |
| 全体の正解（/1,146） | 708（61.8%） | 725（63.3%） | 732（63.9%） | 741（64.7%） |
| Grade 1を正しく1（/442） | 139（31.4%） | 179（40.5%） | 195（44.1%） | 235（53.2%） |
| Grade 1を0とした人数（/442） | 280 | 241 | 224 | 185 |
| Grade 1を2+とした人数（/442） | 23 | 22 | 23 | 22 |
| Grade 0を1とした人数（/551） | 68 | 86 | 100 | 126 |
| Grade 2+を正しく2+（/153） | 88 | 82 | 88 | 82 |

主解析でのMacro-F1の差（ViT − CNN）は **+0.017（95%区間 −0.011～+0.046）**。外側分割と教師クラスで層別し、同じ患者に対するモデル間の対応を保って10,000回再標本化した。学習済みモデルを固定した区間であり、再学習のばらつきは含まない。優越性も同等性も示していない。

副次解析でGrade 1を新たに正解したのは各56人だが、両モデルに共通するのは11人だけだった。一方、新たに1としたGrade 0はCNNで32人、ViTで40人。全体の正解は差し引き24人、16人増えた。元の2+判定を保ったため2+の再現率は変わらず、重み付け後も**両モデルがともに0としたGrade 1は166/442人（37.6%）**残った。ここでいう「見逃し」は画像教師ラベル1を0とする**過小判定**であり、病変を見落としたことを医学的に確認した数ではない。

## 何はまだ言えないか

- 以前から検討してきた同一コホートでの内部検証である。新施設・新規患者への汎化、読影支援としての有効性、患者の予後は検証していない。
- 上位5枚はモデルの確信度で選んだもので、病変が最も大きい5枚ではない。病変マスクとの照合や盲検再読影は行っておらず、過小判定の原因を小病変・画質・教師ラベルの誤りのいずれかに決めることはできない。
- 学内の旧CNNが報告した92.09%は、患者をまたがない分割を設けなかった**画像単位・5分類の正解率**である。今回の患者単位・3分類Macro-F1との差を、性能の低下や分割だけの影響とは解釈しない。
- 次に別集団と比べるには、まず元のグレードの採点単位・部位・定義を文書化し、同じ定義と固定した判定規則で検証する必要がある。今回の発表では外部データや新しい読影結果を用いていない。

本研究の数値は患者単位監査の集計表 `model_metrics.csv`、`paired_differences.csv`、`grade1_joint_predictions.csv`、規則変更の集計表 `decision_tradeoffs.csv`、`rule_change_overlap.csv` に基づく。ここで共有するのは集計値のみで、画像、識別子、臨床表、患者別予測は含まない。

## 原著文献

1. Fazekas F, Chawluk JB, Alavi A, et al. MR signal abnormalities at 1.5 T in Alzheimer's dementia and normal aging. *AJR Am J Roentgenol.* 1987;149:351–356. [DOI](https://doi.org/10.2214/ajr.149.2.351)
2. Kuijf HJ, Biesbroek JM, de Bresser J, et al. Standardized Assessment of Automatic Segmentation of White Matter Hyperintensities and Results of the WMH Segmentation Challenge. *IEEE Trans Med Imaging.* 2019;38:2556–2568. [DOI](https://doi.org/10.1109/TMI.2019.2905770)・[本文](https://pmc.ncbi.nlm.nih.gov/articles/PMC7590957/)
3. Chen YT, Huang YC, Chen HL, et al. Automatic segmentation of white matter lesions on multi-parametric MRI: convolutional neural network versus vision transformer. *BMC Neurol.* 2025;25:5. [DOI](https://doi.org/10.1186/s12883-024-04010-6)・[本文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11697725/)
4. Joo L, Shim WH, Suh CH, et al. Diagnostic performance of deep learning-based automatic white matter hyperintensity segmentation for classification of the Fazekas scale and differentiation of subcortical vascular dementia. *PLOS ONE.* 2022;17:e0274562. [DOI](https://doi.org/10.1371/journal.pone.0274562)・[本文](https://pmc.ncbi.nlm.nih.gov/articles/PMC9477348/)
5. Mu S, Lu W, Yu G, et al. Deep learning-based grading of white matter hyperintensities enables identification of potential markers in multi-sequence MRI data. *Comput Methods Programs Biomed.* 2024;243:107904. [DOI](https://doi.org/10.1016/j.cmpb.2023.107904)・[出版社の公開部分](https://www.sciencedirect.com/science/article/abs/pii/S0169260723005709)
6. Jeon ET, Kim SM, Jung JM. Automated rating of Fazekas scale in fluid-attenuated inversion recovery MRI for ischemic stroke or transient ischemic attack using machine learning. *Sci Rep.* 2025;15:32219. [DOI](https://doi.org/10.1038/s41598-025-17287-5)・[本文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12402271/)
7. Jeong SY, Jung W, Suh CH, et al. Development and validation of a deep learning-based automatic segmentation and classification of cerebral white matter hyperintensities. *Eur Radiol.* 2026;36:4812–4823（オンライン公開2025年）. [DOI](https://doi.org/10.1007/s00330-025-12174-z)・[著者抄録](https://pubmed.ncbi.nlm.nih.gov/41398110/)

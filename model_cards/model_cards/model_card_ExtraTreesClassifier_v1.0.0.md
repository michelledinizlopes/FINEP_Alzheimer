# model_card_ExtraTreesClassifier_v1.0.0

## Model Card for SVC Classifier on Alzheimer's Disease (AD)

## Prediction

Análise do uso de Extra Trees Classifier para classificação entre "Alzheimer" e "Saudável"
baseado em dados de volumetria de 91 regiões de interesse (ROI) do cérebro extraidas através de imagens de ressonância magnética.

## Model Details

### Model Description


- **Developed by**: ENACOM
- **Funded by**: FINEP e ENACOM
- **Model type**: Machine Learning - Extra Trees Classifier

## Uses

Esse modelo deve ser utilizado ao final de um pipeline para processamento de MRI's do projeto FINEP-Alzheimer. A estrutura deste pipeline é apresentada abaixo:

![62df76b307c3f238e28bdbc45b0f775e.png](../_resources/62df76b307c3f238e28bdbc45b0f775e.png)


O classificador precisa ser alimentado com dados de volume de regiões cerebrais gerados durante o pipeline e armazenados em um um arquivo CSV (que é usado como entrada).

Vale destacar que o principal público alvo do projeto são profissionais da área de saúde.

## Bias, Risks, and Limitations

Atualmente o projeto está estruturado apenas para utilização com imagens de ressonâncias magnéticas do em formato Nifti.

## Training Details

### Data Manipulation

Os dados utilizados para treinamento e teste do modelo passaram por uma série de manipulações. O dataset original era formado por um total de 4042 imagens. Para alguns indíviduos do banco de dados foram feitas mais de uma ressonância no mesmo dia, gerando duplicatas, as quais foram removidas. Após isso, foi decidido manter apenas indíviduos que possuiam imagens quando saudáveis e quando diagnosticados com AD, formando um banco de dados longitudinal para o estudo. Após isto o resultado final foi de 308 imagens, com 184 imagens saudáveis e 124 com AD. Este processo é apresentado no fluxograma abaixo:

![de5ecf3a1dac70c124e1c9dffa87ed45.png](../_resources/de5ecf3a1dac70c124e1c9dffa87ed45.png)

Para normalizar os dados de acordo com o intervalo de idade do conjunto de dados, realizamos uma normalização por idade para cada Região de Interesse. Este processo envolveu a criação de uma regressão linear entre a ROI e a idade para o grupo saudável. Os coeficientes 'a' e 'b' dessa regressão representam os parâmetros da reta. Em seguida, dividimos o valor de cada ROI pelo resultado da fórmula (ROI / (a * idade + b)). Essa abordagem permite ajustar os valores das ROI de acordo com as variações na idade, garantindo uma comparação mais precisa entre os diferentes grupos etários.

Para as ROIs que apresentavam uma correlação superior a 70% entre si, optamos por reter apenas uma das regiões. Isso foi feito para evitar redundância e diminuir o número de features de 114 para 91.

[Dataset final](https://dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Alzheimer?path=/model_cards/final_dataset_normalized.csv&version=GBdevelop)

### Training Data

80% da amostra foi utilizada para treinamento do modelo. O que siginifica uma amostra de 99 AD e 147 saudáveis. Abaixo está um ranking das 10 principais features:



![newplot (6).png](../_resources/newplot%20%286%29.png)



### Training Procedure

**Preprocessing**

Ao utilizar o csv providenciado neste model card utilize as seguintes etapas de pré-processamento:

```python
import pandas as pd

df = pd.read_csv("home/enacom/caminho.csv")

columns_to_exclude = ['Subject', 'Session', "GENDER"]

df = df.drop(columns= columns_to_exclude)

df.dropna(axis = 0 , inplace = True)
```
Para dividir entre treino e teste foi utizado a seguinte configuração:

```python
from sklearn.model_selection import train_test_split

X = df.drop(columns=["AD"], axis= 1 )
y = df["AD"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
random_state= 42 , stratify=y)
```

**Training Hyperparameters**

Os seguintes parâmetros foram utilizados no modelo:
```python
from sklearn.ensemble import ExtraTreesClassifier


clf = ExtraTreesClassifier(max_depth=4, max_features="log2", n_estimators=50, random_state=42)

clf.fit(X_train, y_train)
```

## Evaluation

### Testing Data, Factors & Metrics

**Testing Data**

Os dados apresentados aqui foram adquiridos no Ponto de Youden, este é um ponto de corte ótimo em uma curva ROC que maximiza a soma da sensibilidade e especificidade, representando um equilíbrio entre essas duas métricas de desempenho do modelo de classificação. Neste caso o Ponto de Youden obtido foi: 0.469080 e este deve ser o threshold/limiar utilizado para maximizar a performance deste modelo.

**Metrics**

**Precisão** : É a proporção de verdadeiros positivos em relação ao total de resultados positivos previstos pelo modelo.

Precisão: 0.8070175

**Recall** : É a proporção de verdadeiros positivos em relação ao total de resultados positivos reais na
amostra.

Recall: 0.9019608

**Acurácia** : É a porcentagem de respostas corretas que o modelo é capaz de fornecer para um
determinado conjunto de dados.

Acurácia: 0.81

### Results

**Confusion Matrix** : Exibe a distribuição dos registros em termos de suas classes atuais e de suasclasses previstas.

![06ad14a20262a726430c361785742172.png](../_resources/06ad14a20262a726430c361785742172.png)


**ROC-AUC curve** : A curva ROC é uma representação gráfica da performance de um modelo de classificação, mostrando a taxa de verdadeiros positivos em função da taxa de falsos positivos para diferentes pontos de corte. A área sob a curva (AUC) é uma medida da capacidade do modelo de distinguir entre classes, onde um valor maior indica melhor desempenho, chegando a 1 para um modelo perfeito.

![470a006b54ba33ba667a3a497f26d47f.png](../_resources/470a006b54ba33ba667a3a497f26d47f.png)

**PR-AUC** : A curva PR é uma representação gráfica da relação entre precisão e revocação para diferentes valores de threshold em um modelo de classificação. A área sob a curva PR (PR AUC) é uma métrica que quantifica a precisão e a revocação global do modelo, sendo útil especialmente em casos de desbalanceamento de classes.

![42f3f5e86bbac01cc189adccb040a99f.png](../_resources/42f3f5e86bbac01cc189adccb040a99f.png)


## Model Usage

O arquivo do modelo salvo pode ser encontrado no link: [Modelo ExtraTreesClassifier v1.0.0](https://dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Alzheimer?path=/models/ad_predictor/fit_order%3A1.0.0.pkl)

Lembre-se que os valores foram normalizados por uma regressão linear, conforme descrito
previamente. A tabela de referência para essa normalização pode ser encontrada em:
[Tabela Normalização](https://dev.azure.com/enacom/_git/FINEP-Alzheimer?path=/model_cards/final_dataset_curve_parameters.csv&version=GBdevelop). Esta tabela deve ser utilizada como referência para normalização de futuros dados.

Para testar o modelo com um output do pipeline utilize o seguinte código:

```python
import joblib
import pandas as pd 


df1 = pd.read_csv('/home/enacom/tabela_normalização.csv')


df2 = pd.read_csv('/home/enacom/Downloads/arquivo.csv')

for index, row in df1.iterrows():
    ROI = row['ROI']
    a = row['a']
    b = row['b']
    
    df2[ROI] = df2.apply(lambda row: float(row[ROI]) / (a * int(row["Age"]) + b), axis=1)
   
df2["Age"] /= 100

columns_to_select = [
    'Left-Hippocampus',
    'ctx-lh-middletemporal',
    'ctx-rh-parstriangularis',
    'Left-Lateral-Ventricle',
    'Right_choroid_volume',
    'Left-Caudate',
    'Right-Caudate',
]

df = df2[columns_to_select]

df.dropna(axis = 0, inplace = True)

loaded_model = joblib.load('/home/enacom/caminho_modelo.joblib')

y_proba = loaded_model.predict_proba(df)

positive_class_proba = y_proba[:, 1]


y_pred_threshold = (positive_class_proba >= 0.469080)

for prediction in y_pred_threshold:
    if prediction == 1:
        print("Positivo")
    else:
        print("Negativo")
```

> O código mais detalhado para o modelo ExtraTreesClassifier pode ser encontrado no diretório [classic_model](https://dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Alzheimer?path=/notebooks/alzheimer_prediction/classic_models), nos notebooks existem instruções além das aqui apresentadas.



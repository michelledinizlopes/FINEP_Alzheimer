---


# Model Card for SVC Classifier on Alzheimer's Disease (AD) Prediction

Análise do uso de Support Vector Machine Classifier para classificação entre "Alzheimer" e "Saudável" baseado em dados de volumetria de 91 regiões de interesse (ROI) do cérebro extraidas através de imagens de ressonância magnética.

## Model Details

### Model Description

- **Developed by:** ENACOM
- **Funded by:** FINEP e ENACOM
- **Model type:** Machine Learning - Support Vector Machines Classifiers

## Uses

Esse modelo deve ser utilizado ao final de um pipeline para processamento de MRI's do projeto FINEP-Alzheimer. A estrutura deste pipeline é apresentada abaixo:




![Fluxograma Geral_Finep Alzheimer_Final.png](../_resources/Fluxograma%20Geral_Finep%20Alzheimer_Final.png)





O classificador  precisa ser alimentado com dados de volume de regiões cerebrais gerados durante o pipeline e armazenados em um um arquivo CSV (que é usado como entrada).

Vale destacar que o principal público alvo do projeto são profissionais da área de saúde.

## Bias, Risks, and Limitations

Atualmente o projeto está estruturado apenas para utilização com imagens de ressonâncias magnéticas do banco de dados OASIS3.


## Training Details

### Data Manipulation

Os dados utilizados para treinamento e teste do modelo passaram por uma série de manipulações. O dataset original era formado por um total de 4042  imagens. Para alguns indíviduos do banco de dados foram feitas mais de uma ressonância no mesmo dia, gerando duplicatas, as quais foram removidas. Após isso o resultado final foi de 2412 imagens disponíveis para teste. O detalhamento deste processo pode ser visualizado no fluxograma abaixo.

Entretanto, havia um severo desbalanceamento entre os dados, com 263 imagens de AD e 2149 dados de pessoas saudáveis. Para prosseguir com o treinamento do modelo foram retirados 10 individuos que começaram saudáveis e terminaram com Alzheimer para testes futuros. Ao fim, existiam dados de 255 imagens de AD disponíveis. Para criar um dataset balanceado foram selecionadas amostras correspondentes em idade (dentro de um range de mais ou menos 3 anos) e gênero de um grupo controle que não possuia nenhum outro tipo de demência. Gerando um dataset com 510 imagens no total.



![imagem.png](../_resources/imagem.png)



Para normalizar os dados de acordo com o intervalo de idade do conjunto de dados, realizamos uma normalização por idade para cada Região de Interesse. Este processo envolveu a criação de uma regressão linear entre a ROI e a idade para o grupo saudável. Os coeficientes 'a' e 'b' dessa regressão representam os parâmetros da reta. Em seguida, dividimos o valor de cada ROI pelo resultado da fórmula (ROI / (a * idade + b)). Essa abordagem permite ajustar os valores das ROI de acordo com as variações na idade, garantindo uma comparação mais precisa entre os diferentes grupos etários. Além disso a idade do individuo também foi dividida por 100.

Para as ROIs que apresentavam uma correlação superior a 70% entre si, optamos por reter apenas uma das regiões. Isso foi feito para evitar redundância e diminuir o número de features de 114 para 91.

[Dataset final](https://dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Alzheimer?path=/model_cards/final_dataset_normalized.csv&version=GBdevelop)

### Training Data

Os indivíduos foram separados em aproximadamente 20% para teste e 80% para treino, mas não foi possível separar perfeitamente nessas proporções pois não separamos exames e sim indivíduos, de forma que indivíduos não se misturassem entre treino e teste. O que siginifica uma amostra de 204 AD e 211 saudáveis. 

Ao performar um grid search, foi observado uma constância de 10 principais features entre os melhores modelos de SVC, sendo elas listadas abaixo, então reduzimos para utilização de apenas elas e as métricas aumentaram em 5%, em média, para cada modelo.

```python

main_features = ["Left-Inf-Lat-Vent","Right-Inf-Lat-Vent","WM-hypointensities", "Left-Lateral-Ventricle", "Right-Lateral-Ventricle", "Left_choroid_volume", "Right_choroid_volume", "3rd-Ventricle", "hpcr_wm_right", "hpcr_wm_left"]


```

	Ranking da ordem de importância de cada uma das features:




![best_model_features.png](../_resources/best_model_features.png)





### Training Procedure

#### Preprocessing 

Ao utilizar o csv providenciado neste model card utilize as seguintes etapas de pré-processamento:

```python

import pandas as pd 

df = pd.read_csv("home/enacom/caminho_csv.csv")

df = df[["Left-Inf-Lat-Vent","Right-Inf-Lat-Vent","WM-hypointensities", "Left-Lateral-Ventricle", "Right-Lateral-Ventricle", "Left_choroid_volume", "Right_choroid_volume", "3rd-Ventricle", "hpcr_wm_right", "hpcr_wm_left"]]

df = df.drop(columns= columns_to_exclude)

df.dropna(axis = 0, inplace = True)


```


#### Training Hyperparameters

Os seguintes parâmetros foram utilizados no modelo: 
```python
from sklearn.svm import SVC

clf = SVC(probability=True, kernel="rbf", C=10.0, gamma = 0.01, random_state = 42)
```


## Evaluation

### Testing Data, Factors & Metrics

#### Testing Data

A amostra de teste consiste em 51 AD e 43 controles.

Os dados apresentados aqui foram adquiridos no Ponto de Youden, este é um ponto de corte ótimo em uma curva ROC que maximiza a soma da sensibilidade e especificidade, representando um equilíbrio entre essas duas métricas de desempenho do modelo de classificação. Neste caso o Ponto de Youden obtido foi: 0.44 e este deve ser o threshold/limiar utilizado para maximizar a performance deste modelo.


#### Metrics

**Precisão**: É a proporção de verdadeiros positivos em relação ao total de resultados positivos previstos pelo modelo. 

Precisão: 0.66

**Recall**: É a proporção de verdadeiros positivos em relação ao total de resultados positivos reais na amostra.

Recall: 0.75

**Acurácia**:  É a porcentagem de respostas corretas que o modelo é capaz de fornecer para um determinado conjunto de dados.

Acurácia: 0.61

### Results

**Confusion Matrix**: Exibe a distribuição dos registros em termos de suas classes atuais e de suas classes previstas.



![confusion_matrix_best_model.png](../_resources/confusion_matrix_best_model.png)



**ROC-AUC curve**: A curva ROC é uma representação gráfica da performance de um modelo de classificação, mostrando a taxa de verdadeiros positivos em função da taxa de falsos positivos para diferentes pontos de corte. A área sob a curva (AUC) é uma medida da capacidade do modelo de distinguir entre classes, onde um valor maior indica melhor desempenho, chegando a 1 para um modelo perfeito.





![curva_roc_best_model.png](../_resources/curva_roc_best_model.png)




**PR-AUC**: A curva PR é uma representação gráfica da relação entre precisão  e revocação  para diferentes valores de threshold em um modelo de classificação. A área sob a curva PR (PR AUC) é uma métrica que quantifica a precisão e a revocação global do modelo, sendo útil especialmente em casos de desbalanceamento de classes.






![pr_auc_curve_best_model.png](../_resources/pr_auc_curve_best_model.png)




## Model Usage 

O arquivo do modelo salvo pode ser encontrado no link: [Modelo SVC](https://dev.azure.com/enacom/_git/FINEP-Alzheimer?path=/model_cards/svc_best_model.joblib&version=GBdevelop)

Lembre-se que os valores foram normalizados por uma regressão linear, conforme descrito previamente. A tabela de referência para essa normalização pode ser encontrada em: 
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

df = df2[["Left-Inf-Lat-Vent","Right-Inf-Lat-Vent","WM-hypointensities", "Left-Lateral-Ventricle", "Right-Lateral-Ventricle", "Left_choroid_volume", "Right_choroid_volume", "3rd-Ventricle", "hpcr_wm_right", "hpcr_wm_left"]]

df.dropna(axis = 0, inplace = True)

loaded_model = joblib.load('/home/enacom/caminho_modelo.joblib')

y_proba = loaded_model.predict_proba(df)

positive_class_proba = y_proba[:, 1]


y_pred_threshold = (positive_class_proba >= 0.44)

for prediction in y_pred_threshold:
    if prediction == 1:
        print("Positivo")
    else:
        print("Negativo")

```



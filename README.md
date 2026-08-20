# FINEP ALZHEIMER

O projeto Finep Alzheimer ou FINEPrep, é um pipeline de processamento e extração de features de imagens de ressonância magnética no formato Nifti. O projeto busca através de manipulação da imagem obter insumos, que direcionados a modelos de IA são capazes de levantar um alerta sobre um possível diagnóstico de Alzheimer para o individuo estudado.

## Pré-requisitos

Antes de começar, verifique se você atendeu aos seguintes requisitos:

- Sistema operacional compatível `Linux`;
- Possuir Python em versões entre >= 3.10 e < 3.12;
- Ferramenta Docker;
- Ferramenta de gestão de pacotes Poetry;
- FastSurfer na versão `latest`. Pode ser obtido com o comando `docker pull deepmi/fastsurfer:latest`
- Licença do FreeSurfer válida, salva como `FreeSurfer_license.txt` na raiz do projeto. A licença é pessoal e **não é versionada**: obtenha a sua gratuitamente em [https://surfer.nmr.mgh.harvard.edu/registration.html](https://surfer.nmr.mgh.harvard.edu/registration.html) e copie o arquivo recebido para a raiz antes de executar o estágio `fast-surfer`.

> O projeto FINEPrep necessita de uma dependência de outro projeto desenvolvido pela Enacom para geração de modelos de classificação baseados em uma arquitetura U-NET, o arquivo de build desse projeto se encontra no diretório `dependencies` e, o projeto completo pode ser encontrando no [link](https://dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Classifier). Este projeto se faz necessário como dependência para que seja possível utilização dos modelos gerados por ele, sendo estes os de Fissura Coroide e Olhos.

## Instalando FINEPrep

Para instalar o FINEPrep, siga estas etapas:

### Linux e macOS:

Realize o clone do projeto (verifique sempre se o link ainda é válido)

```
git clone https://enacom@dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Alzheimer
```

Acesse o diretório raiz do projeto

```
cd FINEP-Alzheimer/
```

Crie o ambiente virtual (será criado localmente dentro da pasta `.venv` na raiz do projeto)

```
poetry shell
```

Instale as dependências:

```
poetry install
```

Devido a um bug relacionado ao `Pytoch` e a ferramenta `poetry` o comando a seguir deve ser realizado uma única vez durante a configuração inicial do projeto, com o ambiente virtual ativo (seguindo o primeiro comando dessa lista) aplique o seguinte comando:

```
pip3 install "transformers[torch]"
```

#### [Opcional] Realizar o build do projeto

Caso seja necessário utilizar o projeto como um pacote Python o build deste projeto pode ser realizado através do comando abaixo:

```
poetry build
```

Após o build realizado um arquivo .whl será gerado no diretório `dist` é possível intalá-lo em outro projeto através do comando a seguir:

```
poetry add /home/caminho/ate/arquivo.whl
```

> Caso essa abordagem seja utilizada é recomendado ter o arquivo .whl copiado para dentro de um diretório dentro do próprio projeto a que vai ser utilizado

## Usando FINEPrep

Para usar FINEPrep, siga estas etapas:

```python
from finep_alzheimer.fineprep import FINEPrep

prep = FINEPrep(
	age=70, # Idade do indivíduo durante o exame de ressonância
	gender=0, # Sexo biológico do indivíduo (0 = masculino, 1 = feminino)
	subject_id="sub-001", # Identificador do indivíduo
	session="10001", # Identificador do número da sessão da ressonância
	run_id="01", # número da run da sessão (str, int ou None)
	subject="/home/my_user/file.nii.gz", # caminho completo para o arquivo.nii.gz
	output_dir="/home/my_user/output", # caminho completo para o output dos gerados pelo pipeline
	image_validation=True, # Utiliza um fork modificado do DSMRI para realizar a validação da imagem utilizada, pode ser desativado alterando para False
	settings_file="/home/caminho/para/arquivo/settings.ini", # Opcional, caso seja necessário realalizas qualquer configuração além das aqui presentes, copie o arquivo settings.ini para outro diretório, modifique-o e adicione aqui o caminho para o arquivo
)

prep.run()
```

### IMPORTANTE

O arquivo `settings.ini` presente no diretório raiz do projeto determina como deve ser a execução do pipeline, nele estão contidos todos os processos e seus parâmetros, é recomendável manter um back-up deste arquivo antes de realizar qualquer modificação. De preferência realize uma cópia dele renomeada em outro diretório, passando para o pipeline o caminho dessa nova cópia.
Caso alguma modificação em algum modelo seja realizada, informações de Threshold, como os referentes ao ponto de Youden, são adicionados nesse arquivo, como no exemplo a seguir, que está diretamente relacionado ao modelo de classificação de Alzheimer.

```
[model-prediction]
ENABLED = True
THRESHOLD = 0.469080
SAVE = True
```

Por padrão o projeto está configurado para rodar com CPU, mas para uma maior celeridade é recomendado que seja através de uma GPU, caso o hardware possua GPU e software esteja com as configuraçẽos do CUDA corretamente aplicadas, realize a modificação abaixo no arquivo arquivo `settings.ini`:

```
[fast-surfer]
ENABLED = True
DEVICE = gpu # aqui o valor foi alterado para gpu o padrão é cpu
FREESURFER_LICENSE = None
CAST = None
```

### Objeto de saída

O projeto é configurado para retornar um arquivo Json ao término de sua execução, esse arquivo se chama `prediction.json` e se encontra na pasta principal do diretório de output.

## Colaboradores

Agradecemos às seguintes pessoas que contribuíram para este projeto:

<table>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Douglas Alexandre Gomes Vieira</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Eduardo Mazoni Andrade Marçal Mendes</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Hani Camille Yehia</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>José André de Amorim</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Leonardo Daniel Tavares</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Márcio Flávio Dutra Moraes</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Melise Gonzaga Rocha</b>
			</sub>
		  </a>
		</td>
	</tr>
	<tr>
		<td align="center">
		  <a href="#" title="defina o titulo do link">
			<sub>
			  <b>Michelle Diniz Lopes</b>
			</sub>
		  </a>
		</td>
	</tr>
</table>

---

O template desse README pode ser encontrado no [link](https://gist.github.com/lohhans/f8da0b147550df3f96914d3797e9fb89)

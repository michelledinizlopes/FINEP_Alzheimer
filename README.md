# FINEP ALZHEIMER

## Pré-requisitos

Antes de começar, verifique se você atendeu aos seguintes requisitos:

- Sistema operacional compatível `Linux`;
- Possuir Python em versões entre >=3.10 e <3.12;
- Ferramenta Docker;
- Ferramenta de gestão de pacotes Poetry;
- FastSurfer na versão `latest`. Pode ser obtido com o comando `docker pull deepmi/fastsurfer:latest`

> O projeto FINEPrep necessita de uma dependência de outro projeto desenvolvido pela Enacom para geração de modelos de classificação baseados em uma arquitetura U-NET, o arquivo de build desse projeto se encontra no diretório `dependencies` e, o projeto completo pode ser encontrando no [link](https://dev.azure.com/enacom/FINEP-Alzheimer/_git/FINEP-Classifier). Este projeto se faz necessário como dependência para que seja possível utilização dos modelos gerados por ele, sendo estes os de Fissura Coroide e Olhos.

## Instalando FINEPrep

Para instalar o FINEPrep, siga estas etapas:

### Linux e macOS:

Crie o ambiente virtual (será criado localmente dentro da pasta `.venv` na raiz do projeto)

```
poetry shell
```

Instale as dependências:

```
poetry install
```

Por um bug relacionado ao `Tensorflow` e a ferramenta `poetry` o comando a seguir deve ser realizado uma única vez durante a configuração inicial do projeto, com o ambiente virtual ativo (seguindo o primeiro comando dessa lista) aplique o seguinte comando:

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
)

prep.run()
```

Adicione comandos de execução e exemplos que você acha que os usuários acharão úteis. Fornece uma referência de opções para pontos de bônus!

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

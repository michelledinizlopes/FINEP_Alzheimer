# Instrução da maneira como rodar o docker

Pontos:

1) Como executar com docker
2) Como debugar
3) Como executar testes unitários dentro do docker

## Instalação

1) Instalar docker e docker-compose na sua máquina
2) Instalar o VSCode e a extensão do python
3) Crie um arquivo `.env` e `docker-compose.yml` baseado nos arquivos .example:

```bash
cp .env.example .env
cp docker-compose.yml.example docker-compose.yml
```

1) Execute a construção do imagem do docker:

```bash
docker-compose build
```

1) Executar o poetry install para o queue_despatcher:

```bash
cd scripts/queue_despatcher/
poetry shell
poetry install
```

## Execução

1) Para executar o sistema, execute-o:

```bash
make run
```

## Debug

1) Iniciar o sistema com debugador:

```bash
docker-compose run --service-ports science python3 -m debugpy --listen 0.0.0.0:5678 science_rolling_ob_twin/main.py
```

Ou, alternativamente:

```bash
make debug
```

1) Configurar o Visual Studio Code para acessar o debugador.

1.1) Crie o arquivo `.vscode/lauch.json`:

```json
{
    // Use IntelliSense to learn about possible attributes.
    // Hover to view descriptions of existing attributes.
    // For more information, visit: https://go.microsoft.com/fwlink/?linkid=830387
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: Remote Attach",
            "type": "python",
            "request": "attach",
            "connect": {
                "host": "localhost",
                "port": 5678
            },
            "pathMappings": [
                {
                    "localRoot": "${workspaceFolder}",
                    "remoteRoot": "."
                }
            ],
            "justMyCode": true
        }
    ]
}
```

## Erro de permissão negada
Ao tentar executar qualquer comando do docker e tenha aparecido erro de `Permission denied`, execute os seguintes passos:

1) Crie um group docker se ele não existir
```bash
sudo groupadd docker
```

2) Adicione seu usuário ao grup docker
```bash
sudo usermod -aG docker $USER
```

3) Faça ogin no novo group docker
```bash
newgrp docker
```

4) Verifique se o docker pode ser exectado sem root
```bash
docker run hello-world
```

Caso erro ainda persista reinicie o computador
```bash
reboot
```
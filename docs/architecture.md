# Arquitetura: Paridade Local (Docker) <-> AWS

Este projeto foi desenhado para que o ambiente **Local em Docker** (foco inicial, 100% open-source e custo zero) e o ambiente **AWS** compartilhem o mesmo modelo de dados, convenção de pastas e contratos de provedores.

## Visão Comparativa

| Camada | Processo Local (Docker) | Processo Equivalente na AWS |
| :--- | :--- | :--- |
| **Armazenamento de Documentos** | Pasta local `./data/raw/<disciplina>/<arquivo>` | Bucket **Amazon S3** (`s3://mba-kb-raw/<disciplina>/<arquivo>`) |
| **Parsing e Chunking** | `src/parsers.py` + `src/chunker.py` | **AWS Lambda** (ou Bedrock Knowledge Bases Data Automation / custom parser) |
| **Controle de Alterações** | Hash SHA-256 salvo no payload do Qdrant | S3 ETag / SHA-256 ou sync nativo do **Bedrock Knowledge Base** |
| **Modelo de Embeddings** | **Ollama** (`bge-m3`, multilíngue) | **Amazon Bedrock** (`cohere.embed-multilingual-v3` ou `amazon.titan-embed-text-v2:0`) |
| **Banco Vetorial** | **Qdrant** (`qdrant/qdrant:v1.13.4`) | **Amazon S3 Vectors**, **OpenSearch Serverless** ou **Aurora pgvector** |
| **API / Busca** | **FastAPI** (`src/api.py`) + UI web | **API Gateway + Lambda** (ou Bedrock `RetrieveAndGenerate` / `Retrieve`) |

## Fluxo Equivalente

```mermaid
flowchart LR
    subgraph Local["Ambiente Local (Docker)"]
        L1["data/raw/<disciplina>/\n(PDF, TXT, MD, VTT, SRT)"] --> L2["Pipeline Python\n(Parser + Chunker + SHA-256)"]
        L2 --> L3["Ollama\n(bge-m3)"]
        L3 --> L4["Qdrant\n(Coleção mba_notes)"]
        L4 --> L5["FastAPI / CLI / UI\n(localhost:8000)"]
    end

    subgraph AWS["Ambiente AWS (Fase 2)"]
        A1["Amazon S3\n(<disciplina>/arquivo)"] --> A2["Lambda / Bedrock Sync\n(Parser + Chunker)"]
        A2 --> A3["Amazon Bedrock\n(Titan / Cohere Embed)"]
        A3 --> A4["S3 Vectors / OpenSearch\nServerless"]
        A4 --> A5["API Gateway + Lambda\n(Consulta Semântica)"]
    end
```

## Como a Portabilidade Foi Garantida

1. **Abstração de Provedores (`src/providers/`)**:
   - `EmbeddingProvider` define `embed(texts)` e `embed_query(text)`. Trocar Ollama por Bedrock exige apenas implementar `BedrockEmbeddingProvider` mantendo a mesma interface.
   - `VectorStoreProvider` define `ensure_collection`, `upsert_chunks`, `delete_by_source`, `get_indexed_files` e `search`.
2. **Convenção de Pastas e Metadados**:
   - Organizar os arquivos em `data/raw/<disciplina>/<arquivo>` permite derivar automaticamente `discipline`, `source_type` (`pdf` ou `transcript`), `page` e `timestamp` — exatamente os mesmos atributos usados para metadados de filtragem no S3/Bedrock.

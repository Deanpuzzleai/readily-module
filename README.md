# <img src="web/public/mark.svg" alt="" width="32" align="center"> Readily

[Open the workspace](https://readily-shared-920971973825.us-central1.run.app/) · [Open a sample review](https://readily-shared-920971973825.us-central1.run.app/#project/25e1090c06e24a919154e26bf5772f5b/form/1)

Readily helps a compliance analyst find and verify policy language. It links each excerpt to the original PDF, surfaces possible exceptions and leaves every decision to the reviewer.

The demo uses a shared password. Anyone with access can see uploaded files and edit drafts. **Use public or fictional documents only.**

## Review a project

Upload searchable policy PDFs and at least one regulatory document. Each project has its own search index. Open items as they become available.

| Workflow | Input | Reviewer action | Output |
| --- | --- | --- | --- |
| Form review | Submission Review Form and any referenced All Plan Letter (APL) | Compare passages, open the source page, select citations and record a response | CSV response draft |
| Policy review | Policy guide or standalone APL | Review proposed obligations, check source coverage and identify policies to update or write | CSV action list |

In the sample project, open **Question 3** to compare a replacement ride rule with a weather exception. Switch to **Obligations** to inspect the source for each proposed duty. Only selected citations enter the draft.

## Architecture

```mermaid
flowchart TD
    A[React + TypeScript] <-->|Uploads, progress and drafts| B[FastAPI on Cloud Run]
    B --> C[Cloud Run job]
    B <--> D[(Firestore)]
    B <--> E[(Cloud Storage)]
    E -->|Project PDFs| C
    C -->|Pages and index| E
    C --> F[Form questions]
    C --> G[Guide obligations]
    F --> H[Project search and reranking]
    G --> H
    H --> I[Select evidence and compare exceptions]
    I --> J[Verify quotes against source pages]
    J -->|Review items| D
```

Cloud projects use Vertex AI embeddings and Gemini when AI assistance is enabled. The optional OpenAI workflow uses GPT-6.2 Sol for search expansion and GPT-6.3 Astra for obligation extraction and evidence review. The agent can search for missing material, read adjacent text or finish. Code reconstructs citations from source offsets. If the AI allowance runs out, the workspace continues with text search.

## Evidence benchmark

| Experiment | Setup |
| --- | --- |
| Sample | Six form questions and four previously extracted guide items from one policy collection. Code was frozen before sampling. Known prior direct comparisons were excluded. |
| Readily | Production Agents SDK workflow run locally with live APIs, fresh retrieval and an existing index of 6,512 policy vectors |
| Direct Codex | Independent sessions searched the original PDFs with the same tasks and regulatory context. Tools and reading budgets differed. |
| AI judges | Three separate Codex reviewers scored anonymized lists in shuffled order. Each saw the task, regulatory context, quotations and page references. Method, cost and evidence labels were hidden. |
| Scoring | Sum the four rubric scores, average across judges, then weight each task equally. Verify quotations separately against the cited pages. |
| Scope | Measures the usefulness of retrieved evidence on familiar documents. Same-family AI ratings cannot establish regulatory compliance, exhaustive retrieval or guide extraction accuracy. |

| Metric | Readily | Direct Codex |
| --- | ---: | ---: |
| **Mean score / 10** | **8.73** | **8.63** |
| Coverage / 4 | 3.80 | 3.87 |
| Relevance and scope / 3 | 2.43 | 2.17 |
| Ease of review / 2 | 1.50 | 1.70 |
| Preserved conditions / 1 | 1.00 | 0.90 |
| Higher score / tie / lower score | 4 / 2 / 4 | 4 / 2 / 4 |
| Quotes verified on the cited page | 67 / 67 | 73 / 73 |
| Quoted words | 4,304 | 4,600 |

| Additional check | Result |
| --- | --- |
| Paired score difference | +0.10 points for Readily. The 95% interval across 10,000 paired bootstrap samples was −0.67 to +0.87. No clear winner. |
| Direct evidence labels | Reviewers unanimously accepted 4 of 6 proposed direct links. One was disputed and one was judged indirect. |
| Readily run | 10 completed investigations, 33.5 seconds median per task, $1.65 estimated model cost excluding ingestion and guide extraction |

## Run locally

Use Python 3.12 and Node.js 24. Run the following from the repository root in an activated Python virtual environment.

```sh
python -m pip install -r requirements-dev.txt
npm --prefix web ci
npm --prefix web run build
python -m readily.app
```

Open [localhost:8020](http://127.0.0.1:8020/). Local mode uses offline text search, stores projects under `artifacts/projects` and saves drafts in the browser. It requires no cloud credentials or API keys.

```sh
python -m pytest tests -q
npm --prefix web test
```

## Cloud release

For an existing GCP deployment, build with `npm --prefix web run build:cloud`. Run `python -m readily.minilm` to fetch the pinned reranker, then `python -m readily.cloud_package` to stage the image inputs. Build from the printed directory. [The release script](deploy/release.ps1) deploys the same image digest to the service and worker using the configured service accounts, Firestore database, storage bucket and Secret Manager versions.

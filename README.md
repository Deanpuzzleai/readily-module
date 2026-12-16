# <img src="web/public/readily.png" alt="Readily" width="200">

[Open the completed Medi-Cal review](https://readily-shared-vrahwkoevq-uc.a.run.app/#project/600fc1b1a13b454484e727332a47a6c5/form/1) · [Create a project](https://readily-shared-vrahwkoevq-uc.a.run.app/)

Readily helps a compliance analyst find and verify policy language. It links each excerpt to the original PDF, surfaces possible exceptions and leaves every decision to the reviewer.

The demo uses a shared password. Anyone with access can see files and edit drafts. Upload only documents cleared for that audience.

## Review a project

1. Create a project. Add individual policy PDFs or a folder with subfolders. Use PDFs with searchable text.
2. Add a questionnaire and its APL, a policy guide, or both. Each project searches its own policies.
3. Choose text search or AI-assisted review. With AI enabled, select **Use OpenAI for this project** to use the Sol and Astra workflow. Select **Start review**.
4. Open the first item as soon as it appears. Select an excerpt to check its context, including exceptions, on the original page. Save the evidence you want to cite and record your own decision.

| Workflow | Input | Reviewer action | Output |
| --- | --- | --- | --- |
| Form review | Submission Review Form and any referenced All Plan Letter (APL) | Compare passages, open the source page, select citations and record a response | CSV response draft |
| Policy review | Policy guide or standalone APL | Review proposed obligations, check source coverage and identify policies to update or write | CSV action list |

Open **Files** to check original filenames, upload times, sizes, page counts and policy scope. Search excludes policies marked exclusively for a different program. The reader shows redacted text when a document contains a sensitive link.

Open **Form review** to compare a question with the cited wording. Switch to **Obligations** to review individual duties. Use **Inspect source coverage** to check for omissions. Only selected citations enter the draft.

### Pause, cancel or delete

Use **Pause** to stop scheduling work. Requests already sent can finish and incur charges. **Resume** continues after the last published item using the saved extraction and index. If you pause during preparation, that stage starts again using the uploaded files. **Cancel** ends the analysis permanently. Completed results and drafts remain available for review and partial export. In a shared workspace, these actions affect everyone.

To remove an entire project, open **Projects**, select the trash icon beside its name and confirm **Delete project**. Pause or cancel a running analysis first. Deletion removes the project’s files, index, review records and drafts from the workspace. If cleanup is interrupted, choose **Retry deletion**. Cloud Storage’s recovery policy still applies to deleted objects.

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
    F --> H[Project keyword and vector search]
    G --> H
    H --> K[Google Ranking API]
    K --> I[Select evidence and compare exceptions]
    I --> J[Verify quotes against source pages]
    J -->|Review items| D
```

AI-assisted projects use Gemini Embedding 2 on Vertex AI and the US Google Ranking API. Gemini handles analysis by default. The optional OpenAI workflow uses GPT-6.2 Sol for search expansion and GPT-6.3 Astra for obligation extraction and evidence review. Eight workers investigate independent items and publish them in source order.

Each project combines SQLite FTS5 keyword matches with exact similarity search over 768-dimensional passage vectors. The worker sends up to 64 candidates per query to `semantic-ranker-default-005` and interleaves the resulting lists with the original hybrid ranking. If any ranking pass fails, the reader gets the original hybrid order and the reviewer sees a notice.

The worker embeds independent search phrases in parallel, then combines rankings in query order. Within a workspace, an identical guide can reuse verified extraction offsets when the model, prompt, parser and application version match. Readily rebuilds duties from the new upload, retries missing sections and searches only that project's policies. Reviewer decisions stay in their original project.

Astra starts with up to six full passages and short previews of the remaining shortlist. It can open up to six previews together, search for missing material or read adjacent text. Up to three independent calls can run together. The agent keeps prior observations and stable tool definitions for prompt caching. The worker enforces the call limit and reconstructs citations from the original page. A preview alone cannot support a citation. If AI evidence selection fails, Readily flags the item for manual review. Reviewers can also choose text search when creating a project.

## Evaluation

The tests below measure different parts of the workflow. Only a reviewer can determine whether the policies meet a requirement. Exact citations measure whether the quoted text appears at the stated location.

### Deployed Medi-Cal review

| Workflow | Items published | Items with policy excerpts | Items with comparisons to review | Policy excerpts verified |
| --- | ---: | ---: | ---: | ---: |
| Submission Review Form | 64 | 64 | 15 | 420 / 420 |
| ECM guide | 496 proposed obligations | 489 | 83 | 2,784 / 2,784 |

| Check | Result |
| --- | --- |
| Upload and scope | All 376 PDFs matched the local files by SHA-256. Of 373 policies, 251 were searchable and 122 excluded by program scope. The remaining files were the questionnaire, APL and ECM guide. |
| Source verification | All 3,204 policy excerpts and 1,255 regulatory excerpts matched the indexed page text at their recorded offsets. Repeated citations count separately. |
| Manual review | Seven obligations had no suggested policy evidence. The verifier rejected 38 form and 7 guide extraction suggestions. The reader retained full wording for 67 guide selections to preserve scope. No expert labels establish how many obligations the guide contains. |
| One full run | 18 min 49 s from submission to completion with eight review workers. Estimated usage was $55.43 for extraction, search expansion, embeddings, ranking and evidence review. Hosting and storage are separate. |

### Retrieval and ranking

| Test | Method and limits |
| --- | --- |
| Local search | 64 form questions and 6 guide obligations over 6,512 passages in 251 eligible policies. Timings use cached query vectors on one machine and exclude remote calls. |
| Ranking | Four form questions and six guide obligations with 64 fixed candidates each. Both rankers used the same search expansions. One item ran alone and nine ran with four workers. Times cover ranking only. The pilot used Google's global endpoint. |
| Evidence | Two AI reviewers independently compared anonymized Astra outputs for coverage, attribution, scope, exceptions and reading burden. Each item received two votes. Exact quotes confirm source fidelity. No expert labels were available to measure completeness. |

| Local search | Median | p95 |
| --- | ---: | ---: |
| Vector lookup | 1.05 ms | 1.73 ms |
| Keyword lookup | 14.27 ms | 21.64 ms |
| Original query through candidate assembly | 78.67 ms | 95.66 ms |

| Ordering | Ranking time for ten items | Exact citations | Google wins / ties / losses against this ordering |
| --- | ---: | ---: | ---: |
| Google Ranking API | 4.68 s | 69/69 | — |
| Local CPU cross-encoder | 24.14 s | 68/68 | 11 / 5 / 4 |
| Hybrid alone | 0 s | 61/61 | 6 / 8 / 6 |

### Evidence review against a direct PDF search

| Experiment | Setup |
| --- | --- |
| Sample | Six form questions and four previously extracted guide items from one policy collection. Code was frozen before sampling. Known prior direct comparisons were excluded. |
| Readily | Reference configuration with serial SDK tool calls, full shortlist and fresh retrieval over 6,512 passage vectors. The deployed reader uses progressive reading and parallel tools, so the figures below are specific to the reference configuration. |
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

The frontend and API share one Cloud Run service. A separate Cloud Run job processes projects. Firestore stores review items, progress and drafts. Cloud Storage holds PDFs, search snapshots and reusable vectors. Configure separate buckets, databases and service accounts for the private and password-protected workspaces. Only the worker needs access to the OpenAI secret.

The hosted demo is a shared workspace with usage-based billing. Anyone with the password can launch reviews, change drafts and delete projects. Use only approved samples. Individual sign-in, per-user permissions and a reviewed retention policy would be needed before using sensitive operational data.

For an existing GCP deployment, enable `discoveryengine.googleapis.com` and grant the worker service account `discoveryengine.rankingConfigs.rank` alongside its Vertex AI prediction permission. Build with `npm --prefix web run build:cloud`, then run `python -m readily.cloud_package` to stage the image inputs. Build from the printed directory. [The release script](deploy/release.ps1) deploys the same image digest to the service and worker using the configured service accounts, Firestore database, storage bucket and Secret Manager versions.

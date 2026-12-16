# <img src="web/public/readily.png" alt="Readily" width="200">

[Open the workspace](https://readily-shared-vrahwkoevq-uc.a.run.app/) · [Open the Medi-Cal review](https://readily-shared-vrahwkoevq-uc.a.run.app/#project/0091699c9c96475d8ded9796a7e3be53/form/1)

Readily helps a compliance analyst find and verify policy language. It links each excerpt to the original PDF, surfaces possible exceptions and leaves every decision to the reviewer.

The demo uses a shared password. Anyone with access can see files and edit drafts. Upload only documents cleared for that audience.

## Review a project

Choose individual PDFs or a folder of searchable policies, including subfolders. Add at least one regulatory document. Each project has its own search index. Open items as they become available.

| Workflow | Input | Reviewer action | Output |
| --- | --- | --- | --- |
| Form review | Submission Review Form and any referenced All Plan Letter (APL) | Compare passages, open the source page, select citations and record a response | CSV response draft |
| Policy review | Policy guide or standalone APL | Review proposed obligations, check source coverage and identify policies to update or write | CSV action list |

In the Medi-Cal review, open **Files** to see the 373 policies, questionnaire, APL and ECM guide. The list includes upload times, sizes, page counts and original filenames. All 373 policies were parsed. The automated search covers 251 policies and labels 122 with explicit out-of-scope program markings. For a document with a sensitive link, the reader shows redacted text.

The linked review is a partial run with 22 form questions and 22 guide obligations available. Its cancelled status reflects an intentional stop.

Open **Form review** to compare a question with the cited wording. Switch to **Obligations** to review individual duties. Use **Inspect source coverage** to check for omissions. Only selected citations enter the draft.

### Control an analysis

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
    F --> H[Project search and reranking]
    G --> H
    H --> I[Select evidence and compare exceptions]
    I --> J[Verify quotes against source pages]
    J -->|Review items| D
```

AI-assisted projects use Gemini Embedding 2 on Vertex AI and the US Google Ranking API. Gemini handles analysis by default. The optional OpenAI workflow uses GPT-6.2 Sol for search expansion and GPT-6.3 Astra for obligation extraction and evidence review. Eight workers investigate independent items and publish them in source order.

Each project combines SQLite FTS5 keyword matches with exact similarity search over 768-dimensional passage vectors. The worker sends up to 64 candidates per query to `semantic-ranker-default-005` and interleaves the resulting lists with the original hybrid ranking. If any ranking pass fails, the reader gets the original hybrid order and the reviewer sees a notice.

The worker embeds independent search phrases in parallel, then combines rankings in query order. Within a workspace, an identical guide can reuse verified extraction offsets when the model, prompt, parser and application version match. Readily rebuilds duties from the new upload, retries missing sections and searches only that project's policies. Reviewer decisions stay in their original project.

Astra starts with up to six full passages and short previews of the remaining shortlist. It can open up to six previews together, search for missing material or read adjacent text. Up to three independent calls can run together. The agent keeps prior observations and stable tool definitions for prompt caching. The worker enforces the call limit and reconstructs citations from the original page. A preview alone cannot support a citation. If AI evidence selection fails, Readily flags the item for manual review. Reviewers can also choose text search when creating a project.

## Retrieval evaluation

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

## Progressive reading evaluation

| Comparison | Method |
| --- | --- |
| Evidence | Two questions and eight guide duties with frozen retrieval rankings. Tool results were restricted to previously shared excerpts for each item. Four local workers used the live Astra API. |
| Quality | Two independent AI reviewers ranked anonymized evidence for coverage, attribution, relevance and exceptions. Each comparison used one run per item. No expert labels were available. |
| Cost | Estimated Astra investigation charges only. The stable-tools comparison reuses unchanged requests and substitutes matched final calls on the five tasks that exhausted their tool allowance. |

| Initial reading strategy | Total input tokens | Model calls | Verified quotes | Concerns | Cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Up to 32 full passages | 216,769 | 25 | 59 | 4 | $1.57 |
| Same passages, stable tools | 217,339 | 25 | 57 | 4 | $1.16 |
| **Six full passages, previews and stable tools** | **124,103** | **27** | **50** | **4** | **$0.74** |
| Five full passages, previews and stable tools | 140,181 | 30 | 46 | 3 | $0.75 |

| Six-passage preference, wins / ties / losses | Reviewer 1 | Reviewer 2 |
| --- | ---: | ---: |
| Compared with up to 32 full passages | 5 / 2 / 3 | 5 / 2 / 3 |
| Compared with five full passages | 3 / 6 / 1 | 3 / 5 / 2 |

## Reference evidence benchmark

| Experiment | Setup |
| --- | --- |
| Sample | Six form questions and four previously extracted guide items from one policy collection. Code was frozen before sampling. Known prior direct comparisons were excluded. |
| Readily | Earlier Agents SDK reference run with serial tool calls, full shortlist, live APIs, fresh retrieval and an existing index of 6,512 policy vectors |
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

## Speed and evidence quality

| Evaluation | Setup |
| --- | --- |
| Evidence | Two form items and eight previously extracted guide duties from four pairs. Identical tasks, index and ranker. Each run used the full shortlist, fresh search expansion and evidence selection. |
| Assessment | Three blind AI judges per comparison, independently shuffled per item. Same rubric as above. Scores are comparable within a panel. No expert gold labels. |
| Timing and cost | One local run per variant with live APIs. Wall time for ten investigations excludes ingestion and document extraction. Prices are estimated from metered usage. Cache hits and service load varied. |

| Scheduling comparison | Seconds | Cost | Mean / 10 | Verified quotes |
| --- | ---: | ---: | ---: | ---: |
| 4 workers, serial tools | 74.64 | $1.43 | 7.97 | 54/54 |
| 8 workers, serial tools | 46.12 | $1.37 | 7.83 | 56/56 |
| **8 workers, parallel tools** | **37.02** | **$1.65** | **8.07** | **57/57** |
| 8 workers, parallel tools, adaptive pairing | 52.77 | $1.89 | 7.77 | 61/61 |

| Interpretation | Result |
| --- | --- |
| Parallel vs. four workers | 50% lower wall time. The paired score difference was +0.10 with a 95% bootstrap interval of −0.60 to +0.90 across 10,000 resamples. Individual tasks improved or regressed. |
| Adaptive pairing | No pair retained a joint result under the overlap, context and attribution checks. Pairing is disabled by default. The pairing and baseline trials overlapped in time. |

| Model comparison, 8 workers with parallel tools | Seconds | Cost | Mean / 10 | Verified quotes | Quoted words |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sol expansion, Astra review | 37.02 | $1.65 | 7.97 | 57/57 | 3,915 |
| Sol expansion and review | 46.20 | $0.49 | 8.37 | 47/47 | 3,029 |

| Interpretation | Result |
| --- | --- |
| Evidence | A fresh panel rescored the same mixed-model output alongside Sol. Sol produced shorter lists but omitted an age exception. The paired difference was +0.40 for Sol with a 95% bootstrap interval of −0.27 to +1.07. |
| Source extraction | Five identical input windows processed serially, covering 12 form questions and 96 ECM blocks. Both produced the same 20 form checks. Astra proposed 47 guide duties in the sampled blocks and Sol proposed 46. Counts alone cannot establish completeness. |
| Extraction timing and cost | Astra took 46.16 seconds and cost $0.18. Sol took 88.77 seconds and cost $0.08. Two blind reviewers preferred Astra in one guide window, disagreed on another and tied the remaining three windows. |

## Guide investigation pilot

| Method | Wall time | Estimated cost | Verified citations | Quoted words | Blind preferences |
| --- | ---: | ---: | ---: | ---: | ---: |
| **13 independent investigations** | 78.34 s | $1.13 | 79/79 | 6,343 | 2 wins, 2 ties |
| 6 compound investigations | 56.81 s | $0.64 | 40/40 | 3,242 | 2 wins, 2 ties |

| Design | Details |
| --- | --- |
| Sample | From a saved extraction of 442 ECM items, Astra saw 48 duties in eight sections and proposed 11 groups. The first proposal from each of six sections supplied 13 checks. Both runs used the same index, four local workers, Sol expansion and live Astra review. The compound arm includes all grouping calls. Both exclude ingestion and extraction. |
| Review | Two independent AI reviewers evaluated randomized A/B evidence sets for coverage, attribution, qualifications and relevance. They agreed on all six preferences. A compound review omitted a practitioner credentialing qualification. All 13 checks had linked passages in each run. Citation verification measures exact source matches only. |
| Retrieval | On the same 19 phrases in six batches, serial and parallel embedding searches took 4.53 s and 1.64 s in total. All 19 ordered top-25 lists matched. This measures the search step alone. |
| Scope | One run per method on selected related duties. Live investigations remain independent. |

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

For an existing GCP deployment, enable `discoveryengine.googleapis.com` and grant the worker service account `discoveryengine.rankingConfigs.rank` alongside its Vertex AI prediction permission. Build with `npm --prefix web run build:cloud`, then run `python -m readily.cloud_package` to stage the image inputs. Build from the printed directory. [The release script](deploy/release.ps1) deploys the same image digest to the service and worker using the configured service accounts, Firestore database, storage bucket and Secret Manager versions.

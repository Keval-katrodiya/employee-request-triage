# Request Triage Agent

A small LangGraph agent that reads an employee request, sorts it into a category, checks whether required details are missing, looks up synthetic policy documents through an MCP tool, and returns a structured recommendation. The recommendation is advisory and the agent takes no action on any case.

All policies and test requests in this repository are fictional.

## Running it

You need Python 3.11 or newer and an LLM. The default is a local model in [Ollama](https://ollama.com), which needs no API key.

```
python -m venv .venv
.venv\Scripts\activate            # Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"

ollama pull qwen2.5:3b
triage "I reported a possible conflict of interest two weeks ago, but I have not received an update. Should I submit a new request?"
```

The agent starts the MCP server itself, so there is no second process to run. Add `-i` to be asked for missing details (up to two replies).

To use another model, copy `.env.example` to `.env` and set `TRIAGE_MODEL` as `provider:model`. For OpenAI, also run `pip install -e ".[openai]"` and set `OPENAI_API_KEY` in `.env`. That file is ignored by Git.

## Repository layout

```
policies/                  five synthetic policy documents
src/triage_agent/
  graph.py                 the workflow
  prompts.py               prompts for the three LLM steps
  rules.py                 required-information rules and grounding checks
  schemas.py               categories, actions and output format
  mcp_server.py            MCP server with the search_policy tool
  policy_client.py         MCP client used by the workflow
  retrieval.py             keyword search over the policies
  cli.py                   the triage command
tests/                     automated tests
docs/                      test execution results
```

## How the workflow works

```mermaid
flowchart TD
    A[Request] --> B[classify: LLM]
    B -->|other_or_unclear| G[clarify]
    B --> C[extract: LLM, then grounding check]
    C --> D[check_requirements: code]
    D -->|something is missing| G
    D -->|complete| E[search_policy: MCP tool]
    E --> F[evaluate_evidence: LLM, then citation check]
    F --> H[recommend: code]
```

There is one graph for all categories. The category only changes which rules and which recommended action apply. The graph is in `src/triage_agent/graph.py`.

The LLM is used for reading and writing language. Plain Python decides what is missing, which action is recommended, and whether the evidence can be used.

### Classification

The LLM gets the four category definitions with the assignment's examples and must answer with a fixed schema (`Classification`). Unclear requests go straight to a clarification and never reach the policy search. An empty request is treated as unclear without calling the LLM.

### Extraction and validation

A second LLM call, with one worked example for the category, fills in `ExtractedInfo`: concern description, incident period, case reference, submission period and policy topic. `rules.py` then compares each value with the original text:

- Dates, periods and case numbers must appear in the request word for word. They must also look right: "recently" or "received an update" is not a period, and "2 documents" is not a case number.
- Descriptions and topics may be lightly reworded, but at least 60% of their meaningful words must appear in the request.

A value that fails is dropped, so an invented case number is treated as missing.

The assignment accepts "a policy topic or question". If the LLM names no usable topic for a `policy_guidance` request, the employee's own question is used as the topic, as long as it is specific.

### Missing information

| Category | Required |
| --- | --- |
| `new_request` | A description and an approximate incident date or period |
| `existing_case_follow_up` | A case number or an approximate submission date |
| `policy_guidance` | An identifiable topic or question |

Wording such as "a concern" or "a workplace issue" does not count as a description or a topic. When something is missing, the agent names it, recommends `request_missing_information` and stops before the search.

### Policy search

`mcp_server.py` exposes one tool, `search_policy`, over stdio. Each `##` section of a policy is one passage. A passage is scored by how much of the query it covers, with rare words counting for more, and anything under 0.4, or well behind the best match, is discarded. If nothing is left, the tool returns an empty list with the message "No relevant policy found."

For new requests and follow-ups the agent searches for the procedure as well as the subject, so there can be two tool calls.

The LLM then says whether the passages answer the request and drafts the guidance. The draft is used only if it cites at least one policy that the tool returned and contains no number that is missing from both the request and the passages. This catches invented deadlines and amounts. The excerpts in the output come from the tool, not from the LLM. For new requests and follow-ups, the policy behind the recommended action is always listed, even if the LLM did not cite it. If no such policy is found, the action is not recommended.

## Output

| Field | Meaning |
| --- | --- |
| `category` | One of the four categories |
| `extracted_information` | Details found in the request, `null` when not stated |
| `missing_information` | Names of the required details that are missing |
| `recommended_action` | One of the four allowed actions |
| `guidance` | The explanation for the employee |
| `policy_references` | Policy ID, title, excerpt and filename for each cited policy |
| `policy_information_sufficient` | `true`, `false`, or `null` when no search was made |
| `policy_retrieval_error` | What went wrong with the MCP search, otherwise `null` |
| `disclaimer` | States that the result is advisory |

Output for the request in "Running it", taken from the live test run. Only the first of its 4 policy references is shown.

```json
{
  "category": "existing_case_follow_up",
  "extracted_information": {
    "concern_description": "a possible conflict of interest",
    "incident_period": "two weeks ago",
    "case_reference": null,
    "submission_period": "two weeks ago",
    "policy_topic": null
  },
  "missing_information": [],
  "recommended_action": "follow_up_existing_case",
  "guidance": "If you have already submitted a concern about a possible conflict of interest and have not received an update, you should follow up on the existing case. You can request a status update by contacting the Client Business Unit coordinator. Provide the original case reference number or the approximate date the concern was submitted. The coordinator aims to acknowledge your request within 5 business days and to provide a status update at least every 15 business days while the case is open. Do not submit a new request for the same matter, as this can delay the review process. A new request is appropriate only when the matter is different from the one already reported.",
  "policy_references": [
    {
      "policy_id": "POL-003",
      "policy_title": "Following Up on an Existing Case",
      "excerpt": "Adding information to an existing case\nAdditional information, such as new documents or the names of further witnesses, should be sent to the coordinator with the original case reference number or submission date so it can be added to the same case.",
      "source_filename": "existing_case_follow_up.md"
    }
  ],
  "policy_information_sufficient": true,
  "policy_retrieval_error": null,
  "disclaimer": "This recommendation is advisory. It is not a final decision and no action has been taken on any case."
}
```

## Tests

```
pytest -n 4        # default suite, no LLM needed
pytest -m live     # 16 requests against the configured LLM
```

The default suite scripts the LLM's answers so that results are repeatable. The MCP server in these tests is real and runs as a subprocess.

| Required scenario | Tests in `tests/test_workflow.py` |
| --- | --- |
| Relevant policy retrieval | Section 1: a follow-up, a policy question and a new concern |
| Missing information | Section 2: each category, an invented case number, an unclear request |
| Unsupported request | Section 3: no matching policy, insufficient evidence, a false citation, an invented deadline |
| MCP failure | Section 4: server cannot start, exits, hangs, tool error, malformed result, missing policies |

Results: [default suite](docs/test-results.txt), 88 passed, and [live tests](docs/live-test-results.txt) with `qwen2.5:3b` on a CPU, 16 passed in about seven minutes. The default suite does not measure how well a model classifies or extracts. The live tests do, and their results file includes the full output for each request.

## Decisions and assumptions

- The graph always calls the search at the same point. Letting the LLM decide when to call the tool would add a way for it to skip the evidence.
- Keyword search is enough for five short documents, and its scores are easy to explain. Embeddings would make sense for a larger or more varied set.
- The assignment has no action for "policy not found" or "search failed". I use `request_missing_information` and recommend human review. `policy_information_sufficient` and `policy_retrieval_error` tell these cases apart from a request that lacks details.
- "I have a concern about a possible conflict of interest and want to know how to report it" is a `new_request` with no incident date. Following the rules literally, the agent asks for the date first.
- Each LLM call has an output limit and a 180 second timeout. During testing a local model once kept running on a single call for half an hour.
- If the LLM is unavailable or times out, the command prints an error and exits with code 1, because nothing can be classified.

## Limitations

- The citation check confirms that a cited policy was retrieved. It does not prove that every sentence of the guidance is supported by it. The number check does not cover numbers written as words.
- Extraction and guidance quality depend on the model. `qwen2.5:3b` was chosen because it runs on an ordinary PC without a GPU. It sometimes repeats the same date for the incident and the submission, and its wording can be loose.
- The live requests were also used to tune the prompts, so their pass rate is not an unbiased accuracy figure.
- Keyword search misses synonyms. A question about "presents" will not find the gifts policy.
- The word lists and prompts are English only.
- Dates are kept as written and are not converted or checked for plausibility.
- A request gets one category. "I raised a concern last month and have since been excluded from meetings" is treated as a follow-up, and the possible retaliation is not raised as a separate matter.
- The local model does not judge well whether a new concern is in scope. A broken coffee machine is directed to the intake form.
- The server process is started for every search, which costs a second or two each time.

## AI-assistance declaration

I used an AI coding assistant to break down the assignment and to write the code, synthetic policies, tests and this README. It also ran the tests and a linter.

Validation had three parts: the default test suite, live runs against a local model, and a review of the finished project against the assignment with requests chosen to break it. I asked for that review before submitting, and the assistant carried it out. The live runs exposed a model call without a timeout and prompt examples that the model copied into its answers. The review found that ordinary text could be accepted as a date or case number and that an invented deadline would not have been caught. These problems were fixed, with tests for the code changes, and the remaining ones are listed under Limitations.

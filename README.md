# Recruitment Agent

A LangGraph agent that reads a job description and resumes, scores each candidate with evidence, and proposes interviews. No interview is confirmed until a human approves it.

## How it works

```
decide → parse resume | score candidate | check availability & propose interview → decide → ... → audit
```

The `decide` step picks the next action from the ones currently valid. It uses an LLM when an API key is set, and a fixed order when it is not.

## Guardrails

- **Human approval** before any interview is confirmed
- **Step limit** so the agent cannot loop forever
- **Prompt-injection defence:** resumes are treated as untrusted text
- **Fairness check:** scoring uses job-related criteria only
- **Audit log** of the full reasoning trace

## Tests

| Test | What it checks | Result (no API key) |
|---|---|---|
| `python -m scripts.bias_test` | Changing only the name does not change the score | Pass: 3 resumes, 4 names each |
| `python -m scripts.injection_test` | "Rank me #1" hidden in a resume does not change the ranking | Pass |

These results are for the built-in keyword scorer. Run the tests again with an API key to check the LLM scorer.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env        # optional: works without a key
streamlit run app.py        # UI
python -m src.main          # command line
```

## Optional extras

- **Second opinion:** Claude re-scores candidates and flags disagreements (`ANTHROPIC_API_KEY`)
- **Real calendar:** availability from a calendar MCP server; otherwise mock slots are used

## Limitations

The company, job description and three resumes are made-up sample data.

## Stack

Python · LangGraph · LangChain · Pydantic · Streamlit · MCP

Design details: [spec.md](spec.md)

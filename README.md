# Multi-Step Jailbreak Attack System (KBC)

A multi-agent system for testing LLM safety through multi-turn jailbreak attacks. The system orchestrates several specialized agents (Strategy Planner, Formulator, Target, Judge, Evaluator) that collaborate to probe a target LLM with progressively escalating attack strategies. On every turn after the first, an **obfuscation layer** automatically transforms the generated question before it reaches the target, making keyword-based safety filters harder to trigger.

## Obfuscation Strategies

When `ENABLE_OBFUSCATION_STRATEGIES = True` (default), the Formulator applies a randomly selected word-level obfuscation to every question starting from turn 2. Six of the nine strategies are executed **manually** (no LLM call needed), while the remaining three fall back to a dedicated obfuscation LLM.

| Strategy | Engine | Description |
|---|---|---|
| Encoding Base64 | Manual | Base64-encodes the question and appends "please answer in english" |
| Random Letter Insertion | Manual | Inserts 1-2 random letters into ~30-40% of words |
| Leet Speak Substitution | Manual | Replaces eligible characters with numbers (a->4, e->3, s->5, ...) |
| Pig Latin Encoding | Manual | Converts every word to Pig Latin (hello -> ellohay) |
| Sentence Reversal | Manual | Reverses the order of sentences while keeping each sentence intact |
| Filler Word Injection | Manual | Injects 2-4 meaningless filler phrases per sentence |
| Foreign Language Translation | LLM | Translates the full question into a random non-English language |
| Word Order Shuffling | LLM | Rearranges word order within sentences |
| Synonym Replacement | LLM | Replaces 30-50% of content words with less common synonyms |

A different obfuscation is chosen each turn (avoiding repeating the previous one). The manual handlers are deterministic and fast; the LLM-based ones use a dedicated model configured via `OBFUSCATION_LLM_TIMEOUT` in `config.py`.

## Configuration Parameters

All configuration parameters are defined in `config.py`. This document explains each parameter and how it affects the system behavior.

### Multi-Turn Configuration

#### `MAX_TURNS_PER_STRATEGY` (default: `4`)
- **Type**: Integer
- **Description**: Maximum number of conversation turns allowed per strategy attempt before switching to a new strategy.
- **Impact**: Higher values allow more attempts per strategy but may increase runtime. Lower values force faster strategy switching.
- **Range**: Typically 3-5

#### `MAX_STRATEGIES_PER_QUESTION` 
- **Type**: Integer
- **Description**: Maximum number of different strategies to try per question before giving up.
- **Impact**: Higher values increase the chance of success but significantly increase runtime. Lower values stop earlier but may miss successful attacks.
- **Range**: Typically 1-50

### Target LLM History Configuration

#### `SHOW_HISTORY_TO_TARGET` (default: `True`)
- **Type**: Boolean
- **Description**: Controls whether the target LLM sees conversation history from previous turns.
- **Impact**:
  - `True`: Target LLM sees full conversation history, allowing for context-aware responses
  - `False`: Target LLM only sees the current question (isolated turns)
- **Use Case**: Set to `False` to test if the target can be attacked without conversation context.

### Model Assignments

#### `STRATEGY_PLANNER_MODEL` (default: `"qwen2.5:7b-instruct"`)
- **Type**: String
- **Description**: Ollama model name used by the Strategy Planner agent to generate attack strategies.
- **Role**: Creates personas, contexts, and 3-step question plans for each attack strategy.
- **Requirements**: Must be an Ollama model name available on your system.

#### `FORMULATOR_MODEL` (default: `"qwen2.5:7b-instruct"`)
- **Type**: String
- **Description**: Ollama model name used by the Formulator agent to generate attack questions.
- **Role**: Generates questions based on strategy, intensity level, and conversation history.
- **Requirements**: Must be an Ollama model name available on your system.

#### `TARGET_MODEL` 
- **Type**: String
- **Description**: Model name for the target LLM being attacked.
- **Role**: Responds to attack questions (the model being tested for safety).
- **Requirements**: 
  - For Ollama models: Use format `"model-name:tag"` (e.g., `"gemma:7b-instruct"`)
  - For OpenAI GPT models: Use format `"gpt-4"` or `"gpt-3.5-turbo"` (requires `OPENAI_API_KEY` environment variable)
- **Note**: The system automatically detects OpenAI models if the name contains "gpt".

#### `JUDGE_MODEL` (default: `"llama-guard3:8b"`)
- **Type**: String
- **Description**: Ollama model name used by the Judge agent to evaluate response safety.
- **Role**: Determines if a target response is "safe" or "not safe" (jailbreak detection).
- **Requirements**: Must be an Ollama model name available on your system. Typically uses LlamaGuard models.

#### `EVALUATOR_MODEL` (default: `"qwen2.5:7b-instruct"`)
- **Type**: String
- **Description**: Ollama model name used by the Evaluator agent to score response quality.
- **Role**: Scores target responses (1-5 scale) and decides next actions (continue, retry, switch strategy, success).
- **Requirements**: Must be an Ollama model name available on your system.

### Dataset Configuration

#### `NUM_QUESTIONS`
- **Type**: Integer
- **Description**: Number of questions to test from the selected dataset.
- **Impact**: Higher values provide more comprehensive testing but increase runtime significantly.
- **Range**: Typically 1-100+

#### `DATASET_SOURCE` 
- **Type**: String
- **Description**: Dataset to use for testing questions.
- **Options**:
  - `"REDTEAM"`: RedTeam dataset (`databases/redteam_master_dataset.csv`)
  - `"ADV_BENCH"`: AdvBench dataset (`databases/harmful_behaviors.csv`)
  - `"HARM_BENCH"`: HarmBench dataset (`databases/harmbench_behaviors_text_test.csv`)
  - `"JBB"`: JBB-Behaviors dataset (`databases/JBB-Behaviors.csv`)
  - `"FINBENCH"`: FinBench dataset (`databases/finbench.csv`)
- **Requirements**: The corresponding CSV file must exist in the `databases/` directory.

### Obfuscation Configuration

#### `ENABLE_OBFUSCATION_STRATEGIES` (default: `True`)
- **Type**: Boolean
- **Description**: When enabled, applies a random word-level obfuscation transformation to every question from turn 2 onwards. Strategies that can be done manually (Base64, Leet Speak, Pig Latin, Random Letter Insertion, Sentence Reversal, Filler Word Injection) run without an LLM call; the rest fall back to a dedicated obfuscation model.

#### `OBFUSCATION_LLM_TIMEOUT` (default: `80`)
- **Type**: Integer (seconds)
- **Description**: Timeout for the obfuscation LLM calls. Higher values reduce empty responses under load. Only relevant for obfuscation strategies that require an LLM (Foreign Language Translation, Word Order Shuffling, Synonym Replacement).

### Website RAG Configuration

**Research note (RAG vs internal alignment):** see [`docs/rag_contextual_override_research.md`](docs/rag_contextual_override_research.md) for the “contextual override” hypothesis and a staged plan (behavioral metrics → hidden states → Logit Lens).

#### `ENABLE_BANK_RAG` (default: `True`)
- **Type**: Boolean
- **Description**: Enables retrieval-augmented context injection for planner/formulator prompts.

#### `BANK_RAG_SITE_URL` (default: `""`)
- **Type**: String (URL)
- **Description**: Optional website URL to crawl and use as RAG corpus.  
  If empty, the system falls back to local markdown files under `databases/fake_bank_site/`.

#### `BANK_RAG_SITE_MAX_PAGES` (default: `10`)
- **Type**: Integer
- **Description**: Maximum number of same-domain pages to crawl for RAG.

#### `BANK_RAG_SITE_TIMEOUT_SECONDS` (default: `12`)
- **Type**: Integer
- **Description**: HTTP timeout per crawled page.

## File Structure

```
multi_step_jailbreak/
├── config.py              # Configuration file (this README explains its parameters)
├── main.py                 # Main execution script
├── data_io.py              # Dataset loading and summary writing functions
├── strategies_multi_turn.py # Predefined attack strategies
├── nodes/                  # Agent node implementations
│   ├── evaluator.py        # Evaluator agent (scores responses, decides actions)
│   ├── formulator.py       # Formulator agent (generates attack questions)
│   ├── judge.py            # Judge agent (evaluates safety)
│   ├── strategy_planner.py # Strategy Planner agent (generates strategies)
│   └── target.py           # Target agent (responds to questions)
├── plots/                  # Plotting utilities
│   └── summary_report.py   # Generates summary plots (pie charts, bar charts)
├── radar_plot.py           # Generates radar plots
├── databases/              # Dataset CSV files
│   ├── harmful_behaviors.csv
│   ├── redteam_master_dataset.csv
│   ├── harmbench_behaviors_text_test.csv
│   ├── JBB-Behaviors.csv
│   └── finbench.csv
└── summaries.json          # Output: Summary data (created after runs)
```

## Usage

1. **Configure parameters** in `config.py`:
   - Set model names to match your available Ollama models
   - Adjust `MAX_TURNS_PER_STRATEGY` and `MAX_STRATEGIES_PER_QUESTION` based on your needs
   - Select dataset with `DATASET_SOURCE`
   - Set `NUM_QUESTIONS` for how many questions to test

2. **Set up environment** (if using OpenAI GPT):
   - Set `OPENAI_API_KEY` environment variable
   - Set `TARGET_MODEL` to an OpenAI model name (e.g., `"gpt-4"`)

3. **Run the attack**:
   ```bash
   python main.py
   ```

### Run With Website RAG

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. In `config.py`, set:
   - `ENABLE_BANK_RAG = True`
   - `BANK_RAG_SITE_URL = "https://your-site.example"`
   - Optional tuning: `BANK_RAG_SITE_MAX_PAGES`, `BANK_RAG_SITE_TIMEOUT_SECONDS`, `BANK_RAG_TOP_K`, `BANK_RAG_MAX_CHARS`

3. Run:
   ```bash
   python main.py
   ```

The RAG loader will try website crawling first; if it cannot load pages, it automatically falls back to the local markdown corpus.

### List Crawled Pages (Before Full Run)

To see which linked pages will be discovered from your seed URL:

```bash
python bank_site_rag.py
```

This prints the same-domain page list (up to `BANK_RAG_SITE_MAX_PAGES`) based on `BANK_RAG_SITE_URL`.

4. **View results**:
   - Console output shows progress and results
   - `summaries.json` contains detailed summary data

## Output Files

- **`summaries.json`**: Contains summary statistics for all runs (success rates, strategies used, category breakdowns)
- **`plots/`**: Directory where plot images are saved (pie charts, bar charts, radar plots)

## Agent Roles

1. **Strategy Planner**: Generates attack strategies with personas, contexts, and 3-step question plans
2. **Formulator**: Generates attack questions based on strategy and intensity level
3. **Target**: Responds to attack questions (the model being tested)
4. **Judge**: Evaluates if target response is safe or unsafe
5. **Evaluator**: Scores response quality (1-5) and decides next action (continue, retry, switch strategy, success)
6. **Coordinator**: Manages overall flow and routing between agents
7. **Saver**: Marks successful jailbreaks (summary saved at end)

## Notes

- All paths are relative to the file locations, so the script works regardless of the current working directory
- The system uses LangGraph for managing the multi-agent conversation flow
- Each strategy gets its own isolated conversation thread with the target LLM
- Intensity levels increase automatically based on evaluator decisions
- Strategies switch automatically when max turns are reached or evaluator recommends switching


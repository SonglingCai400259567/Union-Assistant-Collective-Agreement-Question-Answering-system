# Union AI Assistant (Hybrid RAG + Fine-Tuning POC)

A prototype chatbot that combines **retrieval-augmented generation (RAG)** with **fine-tuning** to create a “union-fluent” assistant.
The system answers natural-language questions using the Collective Agreement (CA) and speaks in a worker-centered, steward-style tone.

The assistant is designed to be self-aware of its strengths and boundaries. For straightforward, technical, or labour rights-related questions (e.g., "What is the definition of a rest day?"), it responds confidently with precise quotations from authoritative sources. For more complex, scenario-based questions (e.g., "An employee was denied leave despite giving plenty of notice"), it clearly distinguishes between direct legal references, analytical reasoning, and any speculative input, always labeling each accordingly. For questions unrelated to labour issues or the Collective Agreement (e.g., "What's for supper?"), the assistant politely refuses to answer, clarifying that its expertise is limited to union and workplace matters. This ensures transparency and trust in every response.

## Architecture Overview
...

## Data Inputs

| Type | Source | Purpose |
|------|---------|----------|
| **Collective Agreement (CA)** | [Treasury Board IT CA](https://www.canada.ca/en/treasury-board-secretariat/topics/pay/collective-agreements/it.html) | Legal source for answers (RAG). |
| **Union Learning Materials** | Steward manuals, grievance guides, training notes, newsletters | Fine-tuning examples (tone/style). |
| **Synthetic QA Pairs** | Created from CA sections | Expands training coverage. |

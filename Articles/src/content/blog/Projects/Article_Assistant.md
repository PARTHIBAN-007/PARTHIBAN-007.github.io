---
title: Article Assistant
description: AI Agent(MCP), Article Ingestion , Hybrid Retrieval(BM25 + HNSW)
date: 2026-12-05
category: Projects
---
# Building Article Assistant: How an Evidence-Grounded AI Research System Works

Most of us subscribe to more newsletters and technical publications than we can realistically keep up with. Great articles pile up in our inbox or reading list, and finding the time to read—let alone remember—every insight across dozens of posts feels impossible. **Article Assistant** is built to solve that everyday problem: it acts as a personal reading and learning companion that keeps track of the publications you subscribe to, brings in new articles automatically, and helps you learn from them through conversation—grounding every explanation in your saved reading and pointing you back to the original articles whenever you want to dive deeper.

GitHub Repo: [Article Assistant](https://github.com/PARTHIBAN-007/Article-Assistant)

![](Article%20Assistant%20System%20Design.png)
---

## Turning Feeds into Structured Knowledge

Every good research assistant starts with reliable reading material. When a new publication feed is added, the ingestion pipeline takes over in the background. For orchestration, the system uses **Inngest** instead of heavier workflow engines like Airflow or Prefect. While Airflow and Prefect are battle-tested for large data teams, they bring a lot of operational weight for an application pipeline. Inngest shines here because it is built around events and step-level durability: if fetching a page or generating an embedding fails halfway through, Inngest resumes and retries directly from that failed event instead of restarting the entire job from the beginning.

Once an article is fetched, it is extracted cleanly as **Markdown** rather than flat plain text. Keeping headings, lists, and sections intact matters enormously when it is time to split long articles into searchable pieces. Naive chunking simply cuts text after a fixed number of words, which often slices sentences in half and erases the context of which section a paragraph came from. Instead, the system uses **structured recursive chunking**. It respects document headings and splits content along natural boundaries—paragraphs first, then lines, then sentences—while keeping a modest overlap between consecutive pieces inside the same section. That way, every stored passage carries its article title, section heading, and complete thought into search.

To turn those passages into semantic vectors, the pipeline uses **BGE-M3**, a versatile embedding model known for strong performance across diverse and technical writing.

---

## Local Intelligence with Swappable Components

Both the language model and the embedding model are served locally through **Ollama**, keeping the system self-contained and private. Just as important as the models themselves is how the application talks to them. Rather than tying the core logic directly to one provider's library, the architecture relies on **dependency injection through clean interfaces**.

In simple terms, the rest of the application only asks for a standard chat or embedding capability without caring which engine is running underneath. This separation makes the system remarkably flexible: switching from a local model to a cloud provider—or swapping in a lightweight test double during development—takes a simple configuration change without rewriting the agent or ingestion logic.

---

## One Database for Text, Metadata, and Vectors

Instead of introducing a separate standalone vector database and trying to keep it synchronized with a relational database, **PostgreSQL with pgvector** handles everything in one place. Articles, user accounts, chat history, keyword indexes, and vector embeddings all live together with full transactional reliability.

When a user asks a question, the retrieval layer combines two complementary search strategies. **Dense search** uses pgvector's **HNSW** index to find passages that match the *meaning* of the question, even when different words are used. Alongside it, **BM25** keyword search catches exact names, acronyms, and specific terms that vector similarity alone can overlook. Both sets of results are then blended using **Reciprocal Rank Fusion (RRF)**, which promotes passages that rank well across both methods without requiring fragile score tuning. At massive internet scale, a dedicated search cluster like OpenSearch would take this even further, but for an on-premise research assistant, PostgreSQL with pgvector delivers fast hybrid search with a fraction of the operational complexity.

---

## Connecting Tools Cleanly with MCP

As AI applications grow, connecting multiple models or interfaces to multiple backend capabilities quickly turns into a tangled web of custom glue code—often called the M x N integration problem. The **Model Context Protocol (MCP)** solves this by giving tools a single, universal contract. Behind the scenes, the backend exposes capabilities like listing publications, browsing articles by topic, searching the knowledge base, and adding new feeds through one standardized MCP layer, keeping the agent cleanly decoupled from database internals.

---

## An Agentic Loop That Reasons—With Guardrails

Rather than forcing every user message through a rigid, predetermined sequence of steps, Article Assistant uses an **agentic loop**. When a message arrives, the model decides on its own whether a simple greeting needs no tools at all, whether it should browse available publications, or whether a deeper question calls for multiple searches across different topics. It can read what comes back, refine its search, and iterate until it has enough evidence to write a clear, grounded response.

Of course, open-ended loops need boundaries to stay fast and dependable. The system caps how many tool-calling rounds the agent can take in a single turn; if it reaches that limit while still gathering context, it transitions cleanly into a final synthesis step to summarize everything it has found so far rather than failing mid-thought. Likewise, because long conversations eventually approach a model's memory limit, an **auto-summarization** layer quietly steps in once a chat reaches three-quarters of the active context window. Older turns are condensed into a running summary for the model, while the user interface continues to display the full conversation seamlessly.

---

## Seeing Inside Every Decision with Langfuse

Because an agent chooses its own path at runtime, debugging it requires more than standard server logs. **Langfuse** sits across the observability layer to trace every request from start to finish. For each conversation turn, it records what the user asked, which tools the agent chose to invoke, what passages were retrieved, and how the final answer was generated. That visibility makes it easy to verify that the assistant is genuinely reasoning, retrieving real evidence, and staying grounded—turning an opaque AI workflow into a transparent, trustworthy system.
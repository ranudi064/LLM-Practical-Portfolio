# Final Reflection

**Module:** PUSL3205 – Large Language Models and Generative AI

**Programme:** BSc (Hons) Data Science, University of Plymouth

**Portfolio:** LLM Practical Portfolio (Labs 01 to 06)

https://github.com/ranudi064/LLM-Practical-Portfolio.git

---

## 1. Introduction

This module took me from basic text classification to building AI agents that use tools and memory. Each lab added one new idea on top of the last one. I started with a traditional machine learning model, then used an LLM to design a product, built a small transformer, fine-tuned a pre-trained model, connected a model to my own documents with RAG, and finally gave a model tools so it could act on a computer.

In this reflection I go through what I did in each lab, what I learned, how the labs connect, and what I would still like to improve.

---

## 2. Lab-by-Lab Reflection

### Lab 01 – Sentiment Analysis Using Traditional Machine Learning

**What I did:** I cleaned the text from the UCI Sentiment Labelled Sentences dataset (lower-casing, removing punctuation and extra spaces), explored positive and negative examples, built a Bag-of-Words representation, trained models such as SVM and Logistic Regression, and evaluated them with accuracy, precision, recall and F1-score. I also tested the model on new sentences.

**What I learned:**
- Preprocessing changes what the model can see. Small cleaning choices affect the vocabulary and the results.
- Looking at the most frequent words in each class helped me understand what the model was likely to pick up on.
- Accuracy alone does not tell the whole story. Precision, recall and F1-score show what kind of mistakes a model makes.
- A simple model with Bag-of-Words has a clear limit: it ignores word order and context. This became the reason to look at more advanced models later in the module.

### Lab 02 – AI in Everyday Challenges (Group 3: The Food Waster)

**What I did:** My group worked on the problem of student food waste, where students buy too much, forget what they have stored, or throw away leftovers while other students look for affordable food. We used an LLM as a product-development partner to work on a product concept, name, key features, target user and a visual mock-up, and presented it in a short final presentation.

**What I learned:**
- An LLM is most useful when I give it a clear problem, a target user and constraints. Vague prompts gave vague ideas.
- The first answer is rarely the best one. Asking follow-up questions and pushing back on weak ideas gave better results.
- I still had to judge the output myself. The LLM could suggest features, but deciding which ones were realistic and useful for students was my group's job.
- Explaining the problem, the product and how we used the LLM in 2 to 3 minutes taught me to keep a message short and clear.

### Lab 03 – Developing a Tiny Transformer Language Model

**What I did:** Using the TinyStories dataset, I built a small GPT-style model: token and positional embeddings, masked multi-head self-attention, feed-forward layers, residual connections and layer normalisation. I trained it for next-token prediction, plotted training and validation loss, calculated perplexity, generated stories from a starting prompt, and changed the number of layers, heads and epochs to see the effect.

**What I learned:**
- Language models are trained to predict the next token. Everything else, including generated stories, comes from repeating that step.
- Self-attention lets each token look at earlier tokens, and the mask stops it from seeing the future. Without the mask the model would simply cheat during training.
- Residual connections and layer normalisation help deep networks train more stably.
- Loss and perplexity give a number for how well the model predicts text, but reading the generated stories showed me things the numbers did not.
- Changing the model size and training length showed the trade-off between quality, training time and overfitting.

### Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA

**What I did:** I set up the Hugging Face tools (transformers, datasets, peft, trl, accelerate, bitsandbytes), checked the GPU, chose a small instruction-tuned model, created a domain dataset of at least 30 question-and-answer pairs, configured LoRA (and QLoRA with 4-bit quantisation where memory was limited), trained with `SFTTrainer`, and compared the original model with the fine-tuned model on the same questions, including questions that were not in the training data.

**What I learned:**
- Fully fine-tuning an LLM needs a lot of GPU memory. LoRA trains only small adapter weights, and QLoRA adds 4-bit quantisation, so it becomes possible on modest hardware.
- GPUs matter because training is mostly large matrix operations that run in parallel.
- Data quality matters more than data size for a small domain dataset. Clear and consistent question-and-answer pairs lead to better answers.
- Testing on unseen questions is important. It shows whether the model actually learned the domain or only memorised the training examples.
- Comparing before and after with the same questions is a fair way to judge whether fine-tuning helped.

### Lab 05 – RAG Architecture

**What I did:** I built a Retrieval-Augmented Generation app using Python, LangChain, ChromaDB, Ollama (Llama 3.2 3B), the Qwen3 Embedding 0.6B model and Streamlit. I wrote an ingestion script (`ingest.py`) and a RAG pipeline (`rag_pipeline.py`), then extended the app to read multiple PDFs and allow users to upload their own.

**What I learned:**
- RAG answers questions from my own documents instead of relying only on what the model remembers, which reduces made-up answers.
- The pipeline has clear stages: load documents, split them into chunks, create embeddings, store them in a vector database, retrieve the most relevant chunks, and pass them to the LLM with the question.
- Embeddings turn text into vectors, so search works on meaning rather than exact words.
- The quality of the answer depends heavily on retrieval. If the wrong chunks are retrieved, even a good model answers badly.
- Running everything locally with Ollama showed me that a private AI system is possible on a personal computer.

### Lab 06 – Building a Tool-Using AI Agent with Ollama

**What I did:** In Part A, I built a calculator agent with LangChain and Ollama, then added more tools (date and time, Notepad, file search, file creation and system information) and tested them with sample queries. In Part B, I gave the agent memory using SQLite and then combined calculator, memory and RAG search tools. I also worked with Google Calendar tools, set up n8n with Docker, and built an AI agent workflow connected to a local Ollama model.

**What I learned:**
- An agent is an LLM that can decide to call tools. The agent loop, where the model picks a tool, gets the result and continues, is what makes it more than a chatbot.
- Tool descriptions matter. The model chooses tools based on how they are described, so unclear descriptions lead to wrong choices.
- Memory is what lets an agent remember things like a user's name across messages. Without it, every message starts from nothing.
- Combining tools, memory and RAG in one agent showed me how larger assistants are put together.
- n8n showed a low-code way to connect an LLM to real services such as Google Calendar, using OAuth and APIs instead of writing everything from scratch.
- Giving an AI control over files and applications needs care, because mistakes have real effects.

---

## 3. Overall Learning Outcomes

By the end of these labs, I am able to:

| # | Learning outcome | Where I practised it |
|:-:|------------------|----------------------|
| 1 | Preprocess text and build a classical NLP classification pipeline, and evaluate it with suitable metrics | Lab 01 |
| 2 | Use an LLM effectively as a partner for ideation and problem solving, and judge its output critically | Lab 02 |
| 3 | Explain and implement the main parts of a transformer language model | Lab 03 |
| 4 | Train and evaluate a language model using loss and perplexity | Lab 03 |
| 5 | Apply parameter-efficient fine-tuning (LoRA/QLoRA) to adapt a pre-trained LLM to a domain | Lab 04 |
| 6 | Compare base and fine-tuned models fairly using the same and unseen questions | Lab 04 |
| 7 | Build a RAG pipeline with embeddings, a vector database and a local LLM | Lab 05 |
| 8 | Build agents that use tools, memory and retrieval | Lab 06 |
| 9 | Use workflow automation tools (n8n, Docker, Google APIs) to connect an LLM to real services | Lab 06 |
| 10 | Document and present technical work clearly | All labs |

---

## 4. How the Labs Connect

The labs build on each other:

- **Lab 01** gave me a baseline. It showed what a model can and cannot do with simple word counts.
- **Lab 03** showed how modern language models handle context, which Bag-of-Words cannot.
- **Lab 04** showed that I do not need to train a model from scratch. I can adapt an existing one cheaply.
- **Lab 05** added a second way to specialise a model: give it the right documents at question time instead of changing its weights.
- **Lab 06** turned the model into an agent that can use RAG as one of its tools.
- **Lab 02** sat alongside these as a reminder that the point of all this technology is to solve real problems for real people.

Seeing fine-tuning (Lab 04) and RAG (Lab 05) next to each other helped me understand that they solve different problems. Fine-tuning changes how the model behaves or speaks. RAG gives it up-to-date or private knowledge.

---

## 5. Skills I Developed

**Technical skills**
- Python for NLP and machine learning (Pandas, NumPy, NLTK, Scikit-learn)
- PyTorch and Hugging Face tools (Transformers, Datasets, PEFT, TRL)
- LangChain, ChromaDB, Ollama and Streamlit for RAG apps
- Building tool-using agents with memory
- Docker, n8n and API/OAuth setup for automation
- Working with Google Colab and a GPU

**Professional skills**
- Working in a group and presenting a product idea
- Writing lab reports that explain results, not only code
- Organising work in a GitHub repository
- Debugging errors in environments, libraries and model setups

---

## 6. Challenges and What I Would Improve

<!-- Add 2 or 3 real challenges you faced (for example GPU memory in Colab, Ollama or Docker setup, library version errors, Windows tool automation) and how you solved them. Specific problems make the reflection more genuine. -->

If I had more time, I would:
- Test the RAG app with more documents and measure retrieval quality instead of judging it only by eye.
- Use a larger and more varied dataset for fine-tuning, and add a more careful evaluation than a few test questions.
- Train the tiny transformer on more data for longer and compare more model settings.
- Add safety checks and confirmation steps to the agent's file and system tools.
- Try the multi-agent and monitoring project ideas from the end of Lab 06, such as a research monitor or a multi-agent university assistant.

---

## 7. Responsible Use of AI

Working with LLMs in these labs made me think about their limits. Models can sound confident and still be wrong, so I checked outputs instead of trusting them. RAG helps by grounding answers in documents, but it does not remove the need to check. Agents that can open applications and create files need clear limits and human approval for risky actions. I also used AI tools as a helper during the module, but I understood and tested the work myself.

---

## 8. Link to My Future Goals

I want to work towards a first internship in data engineering, machine learning engineering or data science. These labs gave me practical experience that links to all three: cleaning and evaluating data (Lab 01), training and fine-tuning models (Labs 03 and 04), and building pipelines and deployed apps around models (Labs 05 and 06). The ingestion and retrieval work in the RAG lab was close to data engineering, and the agent and n8n work showed me how models fit into real workflows.

---

## 9. Conclusion

This module changed how I think about language models. At the start, an LLM looked like a chat box. Now I can explain how it is built, how it is trained, how it can be adapted, how it can be connected to documents, and how it can be given tools. The most valuable thing I take away is that useful AI systems are made of several parts working together, and that testing and evaluating each part is as important as building it.

---

*Gallage Silva (10967115) · BSc (Hons) Data Science · University of Plymouth*

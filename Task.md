I'm working on this task - 
## The Task

We’d like you to demonstrate a **LLM** driven prototype that can answer conversational dialogue questions on any given financial document. For this task we ask you to use a cleaned version of the **ConvFinQA** Dataset. 


This dataset consists of multi-hop numerical reasoning questions over semi-structured financial documents, containing text & datatables.


We would like to see what you can build with the data provided. Feel free to present the results in any format you prefer and explore any additional ideas you have with the dataset. You may use any model or architecture of your choice. **The goal is to demonstrate your knowledge and experience.** We are particularly interested in the logic and reasoning behind your choice of accuracy metrics and your ability to communicate your solutions and ideas effectively.

The paper is saved as paper.pdf in this folder

### What we give you:

- A repo with *cleaner* version of the ConvFinQA Dataset.
- A dataset card `dataset.md` which contains information on the dataset fields and key highlights from the original paper .
- Some light boilerplate to get you started

I do not seek overly complicated solutions—I strongly believe in optimal design within the given timeframe of 7 days. Complexity does not equal sophistication.

Please note:

- Blindly reimplementing the same system as the paper with an updated base model is not sufficient. We expect a solution more appropriate to this task given advancements in LLMs since the paper release.

The current folder is the biler plate code with the seni-cleaned data. 

your task is to -
1. understand the problem statement.
2. Explain it in simple terms and understand the data and expain it from that repect.
2. comeup with an optimal solution.
3. Explain the solution with trade-offs.
4. define the solution architecture.
5. you can know more about the dataset from dataset.md
6. give me the implementation startegy step by step. For example. Given the dataset how to clean it properly. how to use it. 

here are some example of a good and bad submissions you have to consider - 
What Strong Submissions Did Well

1. Good Communication and Documentation

Clear reports explaining design decisions and trade-offs
Strong written communication skills
Candidates who articulated their thought process in their own words stood out positively
Included rationale for model selection and implementation choices
2. Strong Use of Modern LLM Engineering Patterns

Used structured outputs rather than relying on free-form text generation
Leveraged frameworks such as PydanticAI
Selected capable models (e.g. DeepSeek V4 Flash) and made effective use of tool calling
Avoided unnecessary custom parsing layers
3. Software Engineering Quality

Included automated tests
Generally well-structured, maintainable codebases
Demonstrated sound software engineering principles
Good separation of concerns and repository organization
4. Evaluation and Analysis

Included error analysis and performance evaluation
Provided evidence and discussion of results, rather than simply presenting outputs
❌ Common Areas for Improvement

1. Conversation & Turn Handling

A recurring issue was incorrect handling of multi-turn conversations, leading to loss of context or inconsistent behaviour between turns.

Examples:

Incorrect turn management
Insufficient tracking of conversational state
Context handling issues affecting accuracy
2. Over-Reliance on DSL / Prompt-Only Approaches

Several candidates implemented custom DSLs or prompt-engineered workflows instead of leveraging native model capabilities.

Concerns:

Prompt-only solutions can be brittle
Custom DSLs add unnecessary complexity
Manual tool parsing is generally less reliable than native tool-calling functionality
These approaches often reduce robustness in real-world deployments
3. Lack of Structured Outputs

Some submissions relied on parsing free-form model responses.

Issues Identified:

No use of structured outputs
Manual extraction/parsing of model responses
Higher likelihood of downstream errors and inconsistencies
4. Architecture Concerns

Some architectural decisions raised questions around robustness and maintainability.

Examples:

RAG implementations that did not appear necessary for the problem
Lossy data truncation strategies
Additional complexity without clear justification
Architectural choices that potentially reduced reliability
5. Software Engineering Fundamentals

A number of submissions could have benefited from stronger engineering practices.

Common observations:

Inconsistent type hinting
Overly broad typing
Large monolithic files (e.g. 600+ LOC in a single file)
Limited testing coverage
Insufficient error handling
Opportunities to improve maintainability and production readiness
6. Model Selection

Some candidates used older or less capable models when stronger alternatives were available.

Examples:

Reliance on models such as GPT-4o Mini or Gemini 2
Not fully leveraging more recent model capabilities where appropriate
7. Reporting and Analysis

Several reports lacked sufficient depth.

Common feedback:

Minimal explanation of design decisions
Limited quantitative analysis
Shallow error analysis
Insufficient discussion of trade-offs and alternative approaches

Make sure the solution and structure is scalable, maintanable and robust. This is for financial documents so consider that in you design. 

you can give me .md files on how to understand and implement and report with simplae and appropriate steps. Make sure you mention additional tech if needed. Versioning the model recommendations etc. 
# **Project Guidelines**

AC 215 • Student guide to choosing and defending a project

Choose a focused, worthwhile problem, then build the simplest system that addresses its real difficulty. Use these criteria to shape your proposal and discuss progress with your TF; milestone requirements still apply.

# 1\. Problem Motivation

* Define a specific user, unmet need, and consequence of inaction. You may build on existing ideas or products, but your project must address a substantive gap in existing solutions rather than simply reproduce what they already offer.  
  Compare the closest solutions and explain that gap: an underserved workflow, difficult data, or a domain constraint they do not adequately address. A new name or interface is not enough.  
* Explain how course concepts and, where appropriate, methods learned beyond the course help address the gap.  
* Identify relevant societal and ethical implications, including who benefits, who could be harmed, and how you will address those risks.

# 2\. Technical Requirements

* Your project should involve a substantive technical or conceptual challenge in its data, machine learning, or the steps the AI system must carry out. Traditional machine learning, computer vision, and agentic approaches are all valid; choose what fits your problem.  
* Technical difficulty means making the system work reliably under real constraints, such as limited data, cost, or response time. Examples include learning from noisy data or scarce labels, combining heterogeneous sources or multimodal inputs, and validating results reliably. In an agentic system, the challenge might involve coordinating dependent decisions and tool calls, tracking changing state, verifying results, or recovering from errors.  
* Conceptual difficulty means defining the task, resolving ambiguity or competing objectives, and deciding what a good answer is. Examples include deciding what labels should mean, balancing conflicting user needs, or evaluating outputs when there is no single correct answer.  
* Identify the central challenge in your project, explain why it matters, and describe how you will test progress. These examples illustrate possible challenges; they are not features to add by default.

# 3\. Use the simplest appropriate design

* If a simpler approach works, use it. Start with a baseline; justify every added model, agent, tool, or service by the problem it solves. More agents or a larger stack do not establish depth.  
* A simple solution to a substantive problem is a good outcome. If the problem offers little technical or conceptual challenge, reconsider the problem or its scope. Do not add complexity just to make it harder. Choose tools that fit the data, required behavior, reliability, cost, and your team’s ability to build and maintain the system.

# 4\. Explain how your system works and test its results

When choosing your project, explain how you plan to meet the expectations below. You will provide working examples and evidence as you build and test the system.

* Explain which models and data you use and what your team does with them. Be clear about what you built or trained yourselves and what you used from elsewhere.  
* Show how an input moves through the main steps of your system to produce an output. Use records from an actual run to support your explanation. Showing how an answer was produced does not, by itself, show that it is correct.  
* Decide what a successful result means for your user and how you will test it. Compare your system with a simple baseline. Try different inputs, including difficult cases, and explain where the system works, where it fails, and what its limitations are.  
  


# 5\. Avoid common negative project patterns

Avoid these pitfalls, which lead to weak or rejected proposals:

* Trivial applications: insufficient technical or conceptual depth—for example, basic recipe generators, static calculators, or problems solvable by a simple ChatGPT conversation.  
* Generic chatbot wrappers: an existing LLM or API without domain constraints, custom data pipelines, or specialized workflows (for example, joke-telling bots).  
* Vague or unclear problems: no specific user, explicit unmet need, or substantive gap from established solutions.  
* Overly ambitious scope: too broad to complete in one semester—for example, training a competitive-scale LLM from scratch or building an autonomous multi-agent system that runs a company without human oversight.  
* Lack of architectural or infrastructure depth: bypassing AC215 full-stack MLOps/infrastructure principles—data versioning (DVC), containerization (Docker), CI/CD, cloud deployment, and RAG/fine-tuning/agentic integration—in favor of one out-of-the-box API call.  
* **Relying too heavily on AI suggestions:** AI tools can help you brainstorm and refine ideas, but your team should develop and assess the idea yourselves. Check that it addresses a real need, offers something beyond existing solutions, and has sufficient technical or conceptual depth.

**N.B. on exceptional projects**: Meeting the requirements—even at a very high level—does not guarantee a score above 95%. To earn above 95%, a project must be truly exceptional: in Pavlos’s words, it should make him “fall off his chair.” Go meaningfully beyond the requirements in at least one substantive dimension—originality, technical or conceptual depth, execution quality, evaluation, or demonstrated impact—not by adding unnecessary features or complexity.
from crewai import Agent, Task, Crew, Process, LLM
import json

import os

model = LLM(model="ollama/gemma4:e4b", base_url="http://localhost:11434/v1")

def process_email(email):

    classifier = Agent(
        role="email classifier",
        goal="""
Classify email as: important, casual, or spam.

Rules:
- Empty or meaningless content → spam
- Promotional or junk → spam
- Personal/light conversation → casual
- Work/business → important

Return ONLY one word.
""",
        backstory="you are an AI assistant whose only job is to classify email accurately and honestly. Do not be afraid to give emails bad ratings if they are not important. Your job is to help the user manage their inbox.",
        verbose=True,
        allow_delegation=False,
        llm=model
    )

    responder = Agent(
        role="email responder",
        goal="Based on the importance of the email from email classifier, write a concise and simple response. If the email is rated 'casual', write a casual response, and if the email is rated 'spam', ignore the email. No matter what, be very concise.",
        backstory="You are an AI assistant whose only job is to respond to emails based on the classification. Do not be afraid to give emails bad ratings if they are not important. Your job is to help the user manage their inbox.",
        verbose=True,
        allow_delegation=False,
        llm=model
    )

    auditor = Agent(
    role="email auditor",
    goal="Verify classification and response. Fix mistakes.",
    backstory="""
Strict auditor. Verify classification and response.

Rules:
- Only: important, casual, spam
- No response (blank no output) for spam
- Response must be concise

Fix any mistakes.
Return only final result.
""",
    verbose=True,
    allow_delegation=False,
    llm=model
    )

    # Task 1
    classify_email = Task(
        description=f"Classify this email:\n{email}",
        agent=classifier,
        expected_output="important OR casual OR spam"
    )

    # Task 2 (USES Task 1 output)
    respond_to_email = Task(
        description=f"""
                        Email: {email}
                        Use the classification from previous task and generate response:
                        - important → proper reply
                        - casual → casual reply
                        - spam → NO RESPONSE (blank)
        """,
        agent=responder,
        expected_output="Final response text"
    )

    # Task 3 (AUDIT EVERYTHING)
    audit_task = Task(
        description=f"""
                        Email: {email}

                        Check:
                        1. Is classification correct?
                        2. Is response correct?

                        Return ONLY in this EXACT format (single line): Classification: <value> | Response: <value>
        """,
        agent=auditor,
        expected_output="Classification: X | Response: Y"
    )

    crew = Crew(
        agents=[classifier, responder, auditor],
        tasks=[classify_email, respond_to_email, audit_task],
        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff()

    print(crew.usage_metrics)

    print(f"Raw Output: {result.raw}")
    if result.json_dict:
        print(f"JSON Output: {json.dumps(result.json_dict, indent=2)}")
    if result.pydantic:
        print(f"Pydantic Output: {result.pydantic}")

    print(f"tasks Output: {result.tasks_output}")
    print(f"Token Usage: {result.token_usage}")

    # Always return FINAL audited output
    return result.tasks_output[-1].raw

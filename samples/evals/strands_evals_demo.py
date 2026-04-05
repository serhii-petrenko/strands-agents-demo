from strands import Agent
from strands_evals import Case, Experiment
from strands_evals.evaluators import TrajectoryEvaluator
from strands_evals.extractors import tools_use_extractor
from strands_tools import calculator, current_time


def run_demo_agent(case: Case) -> dict:
    """
    Task function under evaluation.

    It runs a tiny agent with 2 tools and returns:
    - output: final text response
    - trajectory: extracted list of tools used by the agent
    """
    agent = Agent(
        tools=[calculator, current_time],
        system_prompt=(
            "You are a precise assistant. "
            "Use calculator for arithmetic. "
            "Use current_time when the user asks about the current time. "
            "Keep the final answer short and clear."
        ),
        callback_handler=None,  # cleaner eval output
    )

    response = agent(case.input)

    # Extract only tool usage trajectory from the messages
    trajectory = tools_use_extractor.extract_agent_tools_used_from_messages(
        agent.messages
    )

    return {
        "output": str(response),
        "trajectory": trajectory,
    }


def main():
    # Small, lecture-friendly test set
    test_cases = [
        Case[str, str](
            name="math-only",
            input="What is 15% of 230?",
            expected_trajectory=["calculator"],
            metadata={
                "category": "math",
                "expected_tools": ["calculator"],
            },
        ),
        Case[str, str](
            name="time-only",
            input="What time is it right now?",
            expected_trajectory=["current_time"],
            metadata={
                "category": "time",
                "expected_tools": ["current_time"],
            },
        ),
        Case[str, str](
            name="two-tools",
            input="What time is it and what is 25 * 48?",
            expected_trajectory=["current_time", "calculator"],
            metadata={
                "category": "multi_tool",
                "expected_tools": ["current_time", "calculator"],
            },
        ),
    ]

    evaluator = TrajectoryEvaluator(
        rubric="""
Evaluate the tool-usage trajectory.

Focus on:
1. Correct tool selection
2. Proper sequence
3. Efficiency (avoid unnecessary tools)

Use these expectations:
- Arithmetic questions should use calculator
- Time questions should use current_time
- Multi-part questions should use both when needed

Scoring:
- 1.0 = right tools used in a good sequence
- 0.5 = mostly correct, but somewhat inefficient or suboptimal
- 0.0 = wrong tools, missing tools, or clearly poor behavior
""",
        include_inputs=True,
    )

    # The quickstart shows updating the evaluator with extracted tool descriptions
    # to keep evaluation context compact.
    sample_agent = Agent(tools=[calculator, current_time])
    tool_descriptions = tools_use_extractor.extract_tools_description(
        sample_agent,
        is_short=True,
    )
    evaluator.update_trajectory_description(tool_descriptions)

    experiment = Experiment[str, str](
        cases=test_cases,
        evaluators=[evaluator],
    )

    reports = experiment.run_evaluations(run_demo_agent)

    print("=== Strands Evals Demo: Tool Usage Evaluation ===")
    reports[0].run_display()

    # Save experiment definition for reuse
    experiment.to_file("strands_evals_demo")
    print("\nExperiment saved to ./experiment_files/strands_evals_demo.json")


if __name__ == "__main__":
    main()

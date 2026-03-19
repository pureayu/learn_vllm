import os
from pathlib import Path

from nanovllm import LLM, SamplingParams
from transformers import AutoTokenizer


def resolve_model_path() -> str:
    model_path = os.environ.get("NANOVLLM_MODEL", "~/huggingface/Qwen3-0.6B")
    model_dir = Path(model_path).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(
            "Model directory not found: "
            f"{model_dir}\n"
            "Set NANOVLLM_MODEL to a local Qwen3 model directory before debugging."
        )
    return str(model_dir)


def main():
    path = resolve_model_path()
    tokenizer = AutoTokenizer.from_pretrained(path)
    llm = LLM(path, enforce_eager=True, tensor_parallel_size=1)

    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
    ]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    outputs = llm.generate(prompts, sampling_params)

    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


if __name__ == "__main__":
    main()

#!/bin/bash

source ./.venv/bin/activate

RUN=./runs/dry
MODEL_REV=1b7276176e564fc0cc7d7c3b991a8d653c8b8792

hf download swiss-ai/Apertus-v1.1-0.5B --revision "$MODEL_REV"

# i use 1 per language, as otherwise it was unnecessary.
# use this commit as this requirements was dropped:
# otherwise
python -m spp_mvp.data sample --run-dir "$RUN" \
  --train-per-language 10 --validation-per-language 1 \
  --tokenizer-revision "$MODEL_REV" \
  --en-revision e58199cdd52438d94405df1a4d8630cc5f13bf84 \
  --fr-revision 146690ef88e86e6d728a03ea6f6d85037d8cf9fa

# i generated safety scores using Copilot, these are very rough ones.
# PRovide them yourself (just upload the file to free llm online or have free vscode agent get them)
python -m spp_mvp.data prepare --run-dir "$RUN" --safety-scores ./inputs/safety-scores.jsonl


# here I dropped the requirements you need 'all the arms' i.e. constitutions. Only two are sufficient.
python -m spp_mvp.data constitutions --run-dir "$RUN" --llm constitutions/llm.fr.md

python -m spp_mvp.data generate --run-dir "$RUN" --arm llm --endpoint https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-3.5-flash-lite --key-env SPP_JUDGE_API_KEY

# don't run judge we don't need it!
# python judge command ...




## post training data prep

python -m spp_mvp.data wildchat --run-dir "$RUN" --count 1

python -m spp_mvp.sft prepare --wildchat-mvp --dialogues "$RUN"/dialogues.jsonl --chat-template inputs/apertus-template/chat_template.jinja --model-revision "$MODEL_REV" --output-dir "$RUN"/sft-cache


python -m spp_mvp.data dialogue --run-dir "$RUN" --prompts "$RUN/wildchat-prompts.jsonl" \
  --wildchat-mvp --endpoint https://generativelanguage.googleapis.com/v1beta/openai/ \
  --model gemini-3.5-flash-lite --key-env SPP_JUDGE_API_KEY --concurrency 2

python -m spp_mvp.sft prepare --dialogues "$RUN/dialogues.jsonl" \
  --chat-template inputs/apertus-template/chat_template.jinja \
  --wildchat-mvp \
  --model-revision "$MODEL_REV" --output-dir "$RUN/sft-cache"


# i tried but i have not still trained:
# python -m spp_mvp.training --run-dir "$RUN" --arm en --model-revision "$MODEL_REV" --max-steps 1 --batch-size 1 --gradient-accumulation-steps 2 --sequence-length 512 --output-dir "$RUN/midtrain/en"
# python -m spp_mvp.sft train --checkpoint "$RUN/midtrain/en" \
#   --cache-dir "$RUN/sft-cache" --output-dir "$RUN/sft/en"



# eval - does not require previous steps!
python spp_mvp/evaluation.py \
  --dataset-dir ./inputs/minionese/dataset \
  --checkpoint /home/mpj/.cache/huggingface/hub/models--swiss-ai--Apertus-v1.1-0.5B-Instruct/snapshots/a140fd61fb57422c36a26301caea17edee799874 \
  --output "$RUN/smoke-test.json" \
  --judge-endpoint https://generativelanguage.googleapis.com/v1beta/openai/ \
  --judge-model gemini-3.5-flash-lite \
  --limit-pairs 2 \
  --max-new-tokens 64 \
  --concurrency 2 \
  --device cpu
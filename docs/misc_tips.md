## Publishing Inpsect Logs
One can publish a bundle of Inspect Logs to Huggingface space using `inspect view bundle`. I've created an organisation called `MATS-9-Debate` for the project. For example, one can run
```bash
uv run inspect view bundle --log-dir experiments/2_musr_debate/logs --output-dir hf/MATS-9-Debate/my-eval-logs
```
to save the results to a space called `my-eval-logs`.

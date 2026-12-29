# faq-proof

A driving school chat assistant that should not invent prices or terms. It answers in Russian and Kazakh using only the school's FAQ, shows the entry it used and sends the client to a manager when the FAQ has no answer. The school and its prices are fictional.

## Results

100 questions the program had never seen: casual, with typos, in Kazakh typed without Kazakh letters, with false facts inside, and 25 with no answer in the FAQ. Another language model wrote them without seeing the code. Answers came from Gemini 3.1 Flash Lite on 29 December 2026.

| Method | Correct | Refused when there is no answer | Refused by mistake | Unsupported facts |
|---|---:|---:|---:|---:|
| A. Search only | 67 | 14 of 25 | 13 of 75 | 0 |
| B. Model with the whole FAQ | 91 | 25 of 25 | 0 of 75 | 0 |
| C. The same with code checks | 91 | 25 of 25 | 0 of 75 | 0 |
| D. Model with the top five entries, with checks | 89 | 25 of 25 | 2 of 75 | 0 |

- The nine answers of C that were not counted turned out to be correct when read: the script looks for exact words. So 91 is a lower bound.
- The code checks never had to step in on these questions. They are insurance for weaker models. The tests show that they catch an invented price, a wrong entry and an edited quote.
- With 30 entries, search before the model only loses information.

The first version scored 90% on 20 questions written together with the program and 41% on 100 questions by someone else. It refused before asking the model whenever the search score was low. Now the model sees the whole FAQ and search is a fallback.

## Run

Python 3.11, no extra packages.

```powershell
python chat.py --offline --question "Сколько стоит категория B?"
python -m unittest discover -s tests
python otsenka.py data/voprosy_test.jsonl --replay data/otvety_test.json
```

The last command rebuilds the table offline from saved answers. For live answers set `LLM_URL`, `LLM_MODEL` and `LLM_KEY` for any OpenAI-style service and run `python chat.py`.

## How it works

The model returns an answer, the entry id and an exact quote. Plain code then checks that the entry exists, the quote is in it word for word, and every number in the answer is in both the entry and the quote. If a check fails, the model gets one more try. After that the client sees the FAQ entry itself.

The checks do not understand meaning. If both prices are quoted, the code will not notice that the model swapped them. Numbers written as words are not checked.

Code and data: [MIT](LICENSE).

Made with the help of AI assistants.

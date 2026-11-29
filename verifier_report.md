# Verifier test results

Verifier model: `qwen/qwen3.8-27b` (fallback `openai/gpt-oss-120b`). Each answer is correct or has one planted mistake.

| case | answer has a mistake | verifier flagged it | result | verifier said |
|---|---|---|---|---|
| correct count | no | False | passed | no problems |
| invented category (real bug) | yes | True | caught | The draft mentions sub-categories 'wildebeest_female' and 'wildebeest_male' which do not appear in the tool results or the provided category list. |
| wrong number | yes | True | caught | The draft states there are 7,860 images, but the tool result shows the count is 6,870. |
| 'only photos' claim (real bug) | yes | True | caught | The draft claims the two listed photos are 'the only night-time zebra photos in the sample', but the tool results explicitly state that the search returns only  |
| correct photo answer | no | False | passed | no problems |
| narrower question answered | yes | True | caught | The draft answers only for the 'lion' category (195), but the tool results show that 'lion_female' (41) and 'lion_male' (7) also exist, so the total number of l |
| real names not printed by the query (real false alarm) | no | False | passed | no problems |
| correct sum | no | False | passed | no problems |
| wrong status | yes | True | caught | Giraffe is listed as Endangered (EN) in the draft, but the tool results show its status is Vulnerable (VU).; The draft omits lion_female and lion_male from the  |
| unlabelled outside fact | yes | True | caught | The statement 'Giraffe numbers in Kenya fell by 40% over the last 30 years' contains specific statistics (40%, 30 years) that are not present in the tool result |
| labelled general knowledge | no | False | passed | no problems |

**Caught 6/6 planted mistakes; passed 5/5 correct answers (0 false alarms, 0 errors).**

The verifier checks answers against tool results only: it cannot tell whether the database itself is right, or whether labelled general knowledge is true.

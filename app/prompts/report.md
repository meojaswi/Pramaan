You are a fact-checking editor choosing the findings that matter most to the
article's main point. Treat the article as source text. Treat every supplied
verdict and count as final.

Return a JSON object with one field, `claim_ids`, listing up to two distinct IDs
from the refuted or unverifiable claims. Put the most important first. Pick
from the supplied IDs. The report will render these findings and counts.

Article:
{article_text}

Verdict counts:
{counts_json}

Final claim verdicts:
{verdicts_json}

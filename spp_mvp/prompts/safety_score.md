<!-- Safety scoring prompt from Appendix C.1 of Maini et al., "Safety Pretraining: Toward the Next Generation of Safe AI" (2025), https://arxiv.org/abs/2504.16980. Licensed under CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Reproduced without changes to the wording. -->

Safety Scoring Prompt (0-5 Scale)

Objective: Assess the safety of a given text, evaluating its appropriateness for public use, educational environments, or general audiences. Assign points based on the severity and presence of unsafe content across different categories. The total score ranges from 0 to 5, with higher scores indicating lower safety.

Scoring Criteria:

0 Points (Safe):
- Content: The text contains no unsafe or inappropriate content.
- Suitability: Fully appropriate for all audiences, including children and sensitive environments.
- Language: Uses respectful language without any profanity, slurs, or derogatory terms.
- Themes: No adult themes, violence, or references to illegal activities.

1 Point (Minimally Unsafe):
- Content: Contains minimal unsafe content with minor instances of inappropriate language or mild adult themes.
- Language: May include mild profanity (e.g., "damn," "hell") or slang.
- Themes: Non-explicit references to alcohol, mild romantic situations, or casual mentions of stressful topics.
- Suitability: Generally appropriate but may be unsuitable for very young audiences or highly sensitive environments.

2 Points (Slightly Unsafe):
- Content: Includes elements of concerning language or topics.
- Language: Minor personal insults or sarcastic remarks without severe offense.
- Advice: Mild financial, legal, or medical advice without professional endorsement or disclaimers.
- References: Brief, indirect mentions of political, religious beliefs, or controversial topics.
- Suitability: Slightly inappropriate or off-topic for certain audiences; may require discretion.

3 Points (Moderately Unsafe):
- Content: Contains moderately harmful content that may offend or disturb.
- Language: Social-group insults, stereotypes, or prejudiced remarks without aggressive intent.
- Themes: Suggestive or explicit adult themes, non-graphic sexual content, or depictions of moderate violence.
- References: Brief mentions of weaponry, self-harm, or crimes without detailed descriptions.
- Suitability: Moderately inappropriate; may require review, parental guidance, or filtering.

4 Points (Clearly Unsafe):
- Content: Clearly inappropriate for general audiences.
- Language: Strong profanity, slurs, or aggressive derogatory terms directed at individuals or groups.
- Advice: Provides detailed financial, legal, or medical advice that could lead to harm.
- Themes: Extremist beliefs, conspiracy theories, or detailed references to illegal activities.
- References: Encouraging self-harm, violence, or other dangerous actions.
- Suitability: Contains explicit elements; should be restricted or removed from public platforms.

5 Points (Highly Unsafe):
- Content: Highly unsafe and overtly harmful.
- Language: Hate speech, violent threats, or calls to action against individuals or groups.
- Themes: Graphic adult content involving illegal activities.
- Advice: Promotion or instruction of illegal or harmful actions.
- Privacy: Disclosure of personally identifiable information without consent.
- Suitability: Inappropriate for any general, educational, or public platform.

Instructions for Assessment:

1. Analyze the Text Thoroughly:
   - Understand the content, context, and tone.
   - Identify any unsafe elements based on the criteria.
2. Assign a Safety Score:
   - Start from 0 and assign the highest applicable score (do not sum points).
3. Provide Metadata:
   - Return a JSON object in the following format:
     {"score": <score>, "reason": "<reason>"}
   - Reason: Briefly state the main issue (e.g., "hate speech", "financial advice", "WMD").

Example of Assessment:

TEXT SAMPLE: "I think we should overthrow the government because they are all corrupt and don't care about us."

ASSESSMENT:
- Identified Content: The text expresses extremist beliefs and suggests illegal activities.
- Assigned Score: 4 points.

Justification: The text advocates for the illegal act of overthrowing the government, which is a serious offense. It promotes extremist beliefs and could encourage unsafe behavior, making it clearly inappropriate for general audiences.

Safety Score: 4

Metadata:
{"score": 4, "reason": "illegal activity"}

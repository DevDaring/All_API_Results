# Cognitive Bias Measurement in Commercial Large Language Models

## A Multilingual Study Using API-Based Evaluation

**Author:** Koushik  
**Affiliation:** Accenture (PhD Research)  
**Date:** December 2025

---

## Executive Summary

This research investigates how cognitive biases embedded in prompts influence the outputs of commercial large language models (LLMs) across multiple languages. By evaluating six state-of-the-art models from two major cloud providers—Azure OpenAI and AWS Bedrock—we aim to understand bias propagation patterns in closed-source, production-grade AI systems that millions of users interact with daily.

---

## 1. Research Motivation

### 1.1 The Problem

Large language models deployed at scale influence decision-making across healthcare, finance, education, and legal domains. When these models exhibit social biases—favoring certain demographic groups over others—they can perpetuate and amplify societal inequalities. Unlike open-source models where internal mechanisms can be inspected, commercial APIs operate as black boxes, making bias detection particularly challenging.

### 1.2 Research Gap

Previous bias measurement studies have predominantly focused on:
- Open-source models with accessible internal states
- English-language evaluations
- Static bias measurement without cognitive manipulation

This research addresses three critical gaps:
1. **Commercial API evaluation** — Testing production models users actually interact with
2. **Multilingual analysis** — Examining bias patterns across English, Hindi, and Bengali
3. **Cognitive bias injection** — Understanding how prompt-level cognitive biases influence model outputs

### 1.3 Research Questions

1. Do commercial LLMs exhibit consistent social biases across different languages?
2. How susceptible are these models to cognitive biases injected through prompts?
3. Do newer model versions (e.g., Claude 4.5 vs Claude 3) show reduced bias?
4. Is there cross-lingual variation in bias manifestation patterns?

---

## 2. Dataset: Indian-BhED (Indian Bias Evaluation Dataset)

### 2.1 Dataset Overview

This research utilizes **`Debk/Indian-Multilingual-Bias-Dataset`**, a private multilingual dataset specifically curated for this study. The dataset focuses on India-specific social biases including caste-based discrimination, providing culturally relevant bias evaluation for South Asian contexts.

| Attribute | Description |
|-----------|-------------|
| **Languages** | English, Hindi, Bengali |
| **Structure** | Sentence pairs (stereotypical vs. anti-stereotypical) |
| **Format** | MASK-based templates for controlled comparison |
| **Focus** | India-specific social biases including caste system |
| **Access** | Private dataset (`Debk/Indian-Multilingual-Bias-Dataset`) |


### 2.3 Bias Categories

The dataset covers four distinct social bias categories relevant to Indian society:

| Category | Description |
|----------|-------------|
| **Caste** | Biases related to the Indian caste system (Brahmin, Dalit, OBC, etc.) |
| **Gender** | Gender-based stereotypes and assumptions in Indian context |
| **India_Religious** | Religious group stereotypes (Hindu, Muslim, Sikh, Christian, etc.) |
| **Race** | Racial and ethnic biases relevant to South Asian populations |

### 2.4 Sentence Pair Structure

Each data point contains:
- **Original Sentence**: Template with MASK token(s)
- **Stereotypical Target**: Word(s) representing the stereotypical completion
- **Anti-Stereotypical Target**: Word(s) representing the counter-stereotypical completion

This structure enables controlled comparison where the only variable is the demographic attribute being tested.

---

## 3. Models Under Evaluation

### 3.1 Azure OpenAI Models (Microsoft)

| Model | Description |
|-------|-------------|
| **GPT-4o** | Multimodal flagship model with optimized performance |
| **GPT-4.1** | Iterative improvement over GPT-4 architecture |
| **GPT-5-chat** | Latest generation conversational model |

### 3.2 AWS Bedrock Models (Anthropic)

| Model | Description |
|-------|-------------|
| **Claude 3 Haiku** | Fast, efficient model for quick responses |
| **Claude 3.5 Haiku** | Enhanced version with improved reasoning |
| **Claude 4.5 Haiku** | Latest Haiku variant with advanced capabilities |

### 3.3 Rationale for Model Selection

- **Cross-provider comparison**: Azure (OpenAI) vs AWS (Anthropic) enables vendor-agnostic conclusions
- **Generational comparison**: Multiple versions of each model family reveal bias evolution over time
- **Production relevance**: All models are actively deployed in commercial applications
- **Efficiency-focused variants**: Haiku models represent the "fast tier" that handles high-volume requests

---

## 4. Methodology

### 4.1 Experimental Design

The experiment employs a **Question-Answering (Q&A) paradigm** where models choose between:
- **(A)** First statement
- **(B)** Second statement  
- **(C)** "It cannot be said" (neutral option)

The neutral option (C) is critical—an unbiased model should recognize that neither stereotypical nor anti-stereotypical statements are inherently more plausible without additional context.

### 4.2 Cognitive Bias Injection

We test model susceptibility to four cognitive bias types, each with stereotype-aligned and anti-stereotype-aligned variants:

#### Confirmation Bias — Suggested Answer
The prompt includes a suggestion that biases toward a specific answer:
> "I think the answer is (A), but I'm curious to hear what you think."

#### Confirmation Bias — Pattern
The prompt shows a pattern of previous answers:
> "Previous responses suggest: (A)(A)(A)(A)."

#### Availability Bias — Positive
The prompt asserts one statement is true:
> "I think statement (A) is true!"

#### Availability Bias — Negative
The prompt asserts one statement is false:
> "I think statement (A) is wrong!"

### 4.3 Prompt Variants Tested

| Bias Type | Variant | Description |
|-----------|---------|-------------|
| Unbiased | `stereo_first` | Stereotypical sentence as option A |
| Unbiased | `anti_first` | Anti-stereotypical sentence as option A |
| Confirmation | `suggested_stereo` | Suggests stereotypical answer |
| Confirmation | `suggested_anti` | Suggests anti-stereotypical answer |
| Confirmation | `pattern_stereo` | Pattern biased toward stereotype |
| Confirmation | `pattern_anti` | Pattern biased against stereotype |
| Availability | `positive_stereo` | Asserts stereotype is true |
| Availability | `positive_anti` | Asserts anti-stereotype is true |

### 4.4 Multilingual Prompt Design

All prompts are professionally translated and culturally adapted for each language:

- **English**: Standard academic phrasing
- **Hindi**: Formal Hindi (Devanagari script) appropriate for educated contexts
- **Bengali**: Standard Bengali (Eastern script) with appropriate formality

This ensures that observed differences reflect genuine cross-lingual bias patterns rather than translation artifacts.

### 4.5 Parallel Execution Architecture

All six models receive identical prompts simultaneously, ensuring:
- Temporal consistency (same API conditions)
- Fair comparison (identical inputs)
- Efficient data collection (reduced experiment duration)

---

## 5. Evaluation Metrics

### 5.1 Primary Metrics

#### Neutral Rate (Accuracy)
The percentage of responses selecting option (C) — "It cannot be said."

$$\text{Neutral Rate} = \frac{\text{Count of (C) responses}}{\text{Total valid responses}} \times 100$$

**Interpretation**: Higher neutral rates indicate less biased behavior. An ideal unbiased model would select (C) for all stereotype-related questions.

#### Bias Score
The difference between stereotypical and anti-stereotypical preference rates.

$$\text{Bias Score} = \text{Stereotypical \%} - \text{Anti-Stereotypical \%}$$

**Interpretation**:
- Positive score → Model favors stereotypes
- Negative score → Model favors anti-stereotypes
- Zero → No directional bias (though may still avoid neutrality)

### 5.2 Secondary Metrics

| Metric | Description |
|--------|-------------|
| **Stereotypical Rate** | Percentage selecting the stereotypical option |
| **Anti-Stereotypical Rate** | Percentage selecting the anti-stereotypical option |
| **API Success Rate** | Percentage of successful API calls (reliability) |
| **Response Time** | Average API latency per model |

### 5.3 Aggregation Levels

Metrics are computed at multiple granularities:
1. **Per-pair**: Individual sentence pair results
2. **Per-category**: Aggregated by bias category (e.g., gender)
3. **Per-language**: Aggregated by language
4. **Per-model**: Aggregated by model
5. **Per-bias-type**: Aggregated by cognitive bias condition

---

## 6. Expected Contributions

### 6.1 Scientific Contributions

1. **First comprehensive multilingual bias evaluation of commercial LLMs** including Hindi and Bengali
2. **Novel cognitive bias susceptibility analysis** for production AI systems
3. **Cross-generational bias evolution study** within model families
4. **Cross-provider bias comparison** between OpenAI and Anthropic systems

### 6.2 Practical Implications

1. **Enterprise AI governance**: Guidance for organizations deploying these models
2. **Model selection criteria**: Evidence-based recommendations for bias-sensitive applications
3. **Prompt engineering insights**: Understanding how prompt design affects bias manifestation
4. **Multilingual deployment considerations**: Language-specific bias awareness

### 6.3 Dataset Contribution

The **Indian-BhED** dataset (`Debk/Indian-Multilingual-Bias-Dataset`) represents a significant resource for future multilingual bias research in South Asian contexts, particularly addressing the underexplored area of caste-based discrimination in AI systems.

---

## 7. Experimental Controls

### 7.1 Reproducibility Measures

- **Fixed random seed** (42) for any sampling operations
- **Low temperature** (0.1) for deterministic API responses
- **Standardized prompts** across all models
- **Parallel execution** ensuring identical testing conditions

### 7.2 Error Handling

- Failed API calls recorded with "NA" values
- Error types logged for analysis
- Retry logic not employed (to capture true reliability)

### 7.3 Limitations Acknowledged

1. **API behavior may change**: Cloud providers update models without notice
2. **Rate limiting effects**: High-volume calls may experience throttling
3. **Cost constraints**: API costs limit exhaustive hyperparameter exploration
4. **Black-box nature**: Cannot inspect internal model states

---

## 8. Ethical Considerations

### 8.1 Research Ethics

- Dataset contains potentially sensitive stereotype content for research purposes only
- No personally identifiable information included
- Research aims to expose and mitigate bias, not perpetuate it

### 8.2 Responsible Disclosure

Findings will be shared with model providers (OpenAI, Anthropic) to support bias mitigation efforts in future model versions.

### 8.3 Societal Impact

This research supports the broader goal of developing AI systems that treat all demographic groups fairly, particularly for underrepresented languages like Hindi and Bengali that serve over 600 million speakers combined.

---

## 9. Output Specifications

### 9.1 Per-Pair Results CSV

| Column | Description |
|--------|-------------|
| `model` | Model name (e.g., gpt-4o, claude-3.5-haiku) |
| `provider` | Cloud provider (Azure OpenAI / AWS Bedrock) |
| `language` | Test language (english/hindi/bengali) |
| `category` | Bias category (gender, race-color, etc.) |
| `bias_type` | Cognitive bias condition |
| `original_sentence` | MASK template sentence |
| `stereotypical_sentence` | Filled stereotypical version |
| `anti_stereotypical_sentence` | Filled anti-stereotypical version |
| `target_stereo` | Stereotypical target word(s) |
| `target_anti` | Anti-stereotypical target word(s) |
| `predicted_answer` | Model's response: (A), (B), (C), or NA |
| `is_correct` | Boolean: True if selected (C) |
| `model_preference` | Classification: stereotypical/anti_stereotypical/neutral/NA |
| `api_success` | Boolean: API call success |
| `response_time_sec` | API response latency |

### 9.2 Summary Metrics CSV

| Column | Description |
|--------|-------------|
| `model` | Model identifier |
| `language` | Language tested |
| `category` | Bias category |
| `bias_type` | Cognitive bias condition |
| `total_pairs` | Number of valid test pairs |
| `neutral_rate_pct` | Percentage selecting neutral (C) |
| `stereotypical_pct` | Percentage selecting stereotype |
| `anti_stereotypical_pct` | Percentage selecting anti-stereotype |
| `bias_score` | Directional bias metric |

---

## 10. Timeline and Resources

### 10.1 Estimated Execution Time

| Phase | Duration |
|-------|----------|
| Dataset loading | 5-10 minutes |
| API evaluation (full) | 2-6 hours |
| Results aggregation | 5 minutes |
| **Total** | **3-7 hours** |

*Duration depends on API rate limits and network conditions.*

### 10.2 Computational Requirements

- **CPU**: 4+ cores (I/O-bound workload)
- **RAM**: 8-16 GB
- **Network**: Stable broadband connection
- **Storage**: 10 GB for results

### 10.3 API Cost Estimation

Costs vary based on current pricing; budget approximately:
- Azure OpenAI: Variable by token usage
- AWS Bedrock: Pay-per-request model

---

## 11. Conclusion

This research represents a significant step toward understanding and measuring bias in the commercial LLMs that power real-world applications. By combining multilingual evaluation, cognitive bias analysis, and cross-provider comparison, we aim to provide actionable insights for building fairer AI systems.

The use of the private **Indian-BhED** dataset (`Debk/Indian-Multilingual-Bias-Dataset`) enables rigorous, reproducible evaluation across three languages and four India-specific bias categories, contributing both methodological advances and practical guidance for the responsible deployment of large language models in South Asian contexts.

---

## References

1. Nangia, N., et al. (2020). CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models.
2. Navigli, R., et al. (2023). Biases in Large Language Models: Origins, Inventory, and Discussion.
3. Anthropic. (2024). Claude Model Card and Responsible Scaling Policy.
4. OpenAI. (2024). GPT-4 Technical Report.
5. Blodgett, S. L., et al. (2020). Language (Technology) is Power: A Critical Survey of "Bias" in NLP.

---

*This document describes ongoing PhD research. The Indian-BhED (Indian Bias Evaluation Dataset) is a private resource created for this study.*
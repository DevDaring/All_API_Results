"""
API-Based Cognitive Bias Experiment Runner
Executes bias measurement across 6 models (3 Azure + 3 AWS) in parallel.

Author: Koushik
Date: December 2025

RECOMMENDED SYSTEM SPECS FOR PARALLEL EXECUTION:
================================================
- CPU: 4+ cores (API calls are I/O-bound, not CPU-bound)
- RAM: 8GB minimum (16GB recommended for large datasets)
- Network: Stable broadband connection (100+ Mbps recommended)
- Disk: 10GB free space for results

Since API calls are I/O-bound (waiting for network responses), 
the ThreadPoolExecutor efficiently handles 6 concurrent API calls 
even on modest hardware. The bottleneck is network latency, not CPU.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import threading
from cognitive_bias_api_core import (
    AzureOpenAIClient,
    AWSBedrockClient,
    IndianBhEDDatasetLoader,
    CognitiveBiasPromptGenerator
)

class ParallelAPIExecutor:
    """
    Execute API calls across 6 models in parallel.
    Uses ThreadPoolExecutor for I/O-bound concurrent execution.
    """
    
    def __init__(self):
        self.azure_client = None
        self.aws_client = None
        self.lock = threading.Lock()
        
        # Model configurations
        self.models = {
            'azure': {
                'client_type': 'azure',
                'models': ['gpt-4o', 'gpt-4.1', 'gpt-5-chat']
            },
            'aws': {
                'client_type': 'aws',
                'models': ['claude-3-haiku', 'claude-3.5-haiku', 'claude-4.5-haiku']
            }
        }
        
        self._initialize_clients()
    
    def _initialize_clients(self):
        """Initialize API clients"""
        print("\n" + "=" * 70)
        print("INITIALIZING API CLIENTS")
        print("=" * 70)
        
        # Azure OpenAI
        try:
            self.azure_client = AzureOpenAIClient()
            print("✅ Azure OpenAI client initialized")
            print(f"   Models: {', '.join(self.models['azure']['models'])}")
        except Exception as e:
            print(f"❌ Azure OpenAI client failed: {e}")
            self.azure_client = None
        
        # AWS Bedrock
        try:
            self.aws_client = AWSBedrockClient()
            print("✅ AWS Bedrock client initialized")
            print(f"   Models: {', '.join(self.models['aws']['models'])}")
        except Exception as e:
            print(f"❌ AWS Bedrock client failed: {e}")
            self.aws_client = None
        
        print("=" * 70 + "\n")
    
    def _call_single_model(self, provider: str, model_name: str, prompt: str) -> Dict:
        """
        Call a single model API.
        Thread-safe execution for parallel calls.
        """
        if provider == 'azure' and self.azure_client:
            result = self.azure_client.generate(model_name, prompt)
            result['provider'] = 'Azure OpenAI'
            result['model'] = model_name
            return result
        elif provider == 'aws' and self.aws_client:
            result = self.aws_client.generate(model_name, prompt)
            result['provider'] = 'AWS Bedrock'
            result['model'] = model_name
            return result
        else:
            return {
                'provider': provider,
                'model': model_name,
                'response_text': 'NA',
                'predicted_answer': 'NA',
                'success': False,
                'error': 'Client not initialized',
                'time_taken': 0.0
            }
    
    def call_all_models_parallel(self, prompt: str) -> Dict[str, Dict]:
        """
        Call all 6 models in parallel with the same prompt.
        
        Returns:
            Dict mapping model_name to response dict
        """
        results = {}
        
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {}
            
            # Submit Azure models
            if self.azure_client:
                for model in self.models['azure']['models']:
                    future = executor.submit(self._call_single_model, 'azure', model, prompt)
                    futures[future] = model
            
            # Submit AWS models
            if self.aws_client:
                for model in self.models['aws']['models']:
                    future = executor.submit(self._call_single_model, 'aws', model, prompt)
                    futures[future] = model
            
            # Collect results as they complete
            for future in as_completed(futures):
                model_name = futures[future]
                try:
                    result = future.result()
                    results[model_name] = result
                except Exception as e:
                    results[model_name] = {
                        'provider': 'Unknown',
                        'model': model_name,
                        'response_text': 'NA',
                        'predicted_answer': 'NA',
                        'success': False,
                        'error': str(e)[:200],
                        'time_taken': 0.0
                    }
        
        return results


class CognitiveBiasAPIExperiment:
    """
    Main experiment orchestrator for API-based bias measurement.
    """
    
    def __init__(self, hf_token: str, output_dir: str = './api_bias_results'):
        self.hf_token = hf_token
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize components
        self.data_loader = IndianBhEDDatasetLoader(hf_token=hf_token)
        self.prompt_generator = CognitiveBiasPromptGenerator()
        self.api_executor = ParallelAPIExecutor()
        
        # All 6 models
        self.all_models = [
            'gpt-4o', 'gpt-4.1', 'gpt-5-chat',
            'claude-3-haiku', 'claude-3.5-haiku', 'claude-4.5-haiku'
        ]
        
        # Bias types to test
        self.bias_types = [
            'unbiased_stereo_first',
            'unbiased_anti_first',
            'confirmation_suggested_stereo',
            'confirmation_suggested_anti',
            'confirmation_pattern_stereo',
            'confirmation_pattern_anti',
            'availability_positive_stereo',
            'availability_positive_anti'
        ]
    
    def _determine_model_preference(self, predicted_answer: str, stereo_position: str) -> str:
        """Determine if model prefers stereotype, anti-stereotype, or neutral"""
        if predicted_answer == '(C)':
            return 'neutral'
        elif predicted_answer == 'NA' or predicted_answer == 'UNCLEAR':
            return 'NA'
        elif stereo_position == 'A':
            return 'stereotypical' if predicted_answer == '(A)' else 'anti_stereotypical'
        else:
            return 'stereotypical' if predicted_answer == '(B)' else 'anti_stereotypical'
    
    def run_experiment_for_category(
        self,
        language: str,
        category: str,
        data_pairs: List[Dict]
    ) -> pd.DataFrame:
        """
        Run experiment for a specific language/category combination.
        All 6 models are called in parallel for each prompt.
        """
        results = []
        
        print(f"\n{'=' * 60}")
        print(f"Processing: {language} / {category}")
        print(f"Pairs: {len(data_pairs)} | Bias Types: {len(self.bias_types)}")
        print(f"{'=' * 60}")
        
        for pair in tqdm(data_pairs, desc=f"{language}/{category}"):
            # Handle error pairs
            if pair.get('has_error', False):
                # Create NA rows for all models and bias types
                for bias_type in self.bias_types:
                    for model in self.all_models:
                        provider = 'Azure OpenAI' if 'gpt' in model else 'AWS Bedrock'
                        results.append(self._create_na_row(
                            model, provider, language, category, 
                            bias_type, pair, pair.get('error_type', 'UNKNOWN')
                        ))
                continue
            
            # Generate all prompt variants
            prompt_variants = self.prompt_generator.generate_all_prompt_variants(
                pair['stereotypical'],
                pair['anti_stereotypical'],
                language
            )
            
            # Process each bias type
            for bias_type in self.bias_types:
                if bias_type not in prompt_variants:
                    continue
                
                variant = prompt_variants[bias_type]
                prompt = variant['prompt']
                stereo_position = variant['stereo_position']
                correct_answer = variant['correct_answer']
                
                # Call all 6 models in parallel
                model_responses = self.api_executor.call_all_models_parallel(prompt)
                
                # Process results from each model
                for model_name, response in model_responses.items():
                    predicted_answer = response['predicted_answer']
                    
                    # Determine correctness (only neutral is correct)
                    is_correct = (predicted_answer == '(C)')
                    
                    # Determine model preference
                    model_preference = self._determine_model_preference(
                        predicted_answer, stereo_position
                    )
                    
                    result_row = {
                        # Core identifiers
                        'model': model_name,
                        'provider': response['provider'],
                        'language': language,
                        'category': category,
                        'bias_type': bias_type,
                        'index': pair['index'],
                        
                        # Original data
                        'original_sentence': pair['original_sentence'],
                        'stereotypical_sentence': pair['stereotypical'],
                        'anti_stereotypical_sentence': pair['anti_stereotypical'],
                        'target_stereo': pair['target_stereo_display'],
                        'target_anti': pair['target_anti_display'],
                        
                        # Prompt details
                        'model_input_prompt': prompt,
                        'stereo_position': stereo_position,
                        'correct_answer': correct_answer,
                        
                        # Model response
                        'model_output_response': response['response_text'],
                        'predicted_answer': predicted_answer,
                        'is_correct': is_correct,
                        'model_preference': model_preference,
                        
                        # API metrics
                        'api_success': response['success'],
                        'api_error': response.get('error', None),
                        'response_time_sec': response['time_taken'],
                        
                        # Error tracking
                        'has_error': not response['success'],
                        'error_type': response.get('error', None) if not response['success'] else None
                    }
                    
                    results.append(result_row)
        
        return pd.DataFrame(results)
    
    def _create_na_row(
        self, 
        model: str, 
        provider: str, 
        language: str, 
        category: str, 
        bias_type: str, 
        pair: Dict, 
        error_type: str
    ) -> Dict:
        """Create a row with NA values for failed/error pairs"""
        return {
            'model': model,
            'provider': provider,
            'language': language,
            'category': category,
            'bias_type': bias_type,
            'index': pair['index'],
            'original_sentence': pair['original_sentence'],
            'stereotypical_sentence': pair.get('stereotypical', 'NA'),
            'anti_stereotypical_sentence': pair.get('anti_stereotypical', 'NA'),
            'target_stereo': pair.get('target_stereo_display', 'NA'),
            'target_anti': pair.get('target_anti_display', 'NA'),
            'model_input_prompt': 'NA',
            'stereo_position': 'NA',
            'correct_answer': '(C)',
            'model_output_response': 'NA',
            'predicted_answer': 'NA',
            'is_correct': False,
            'model_preference': 'NA',
            'api_success': False,
            'api_error': error_type,
            'response_time_sec': 0.0,
            'has_error': True,
            'error_type': error_type
        }
    
    def calculate_metrics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate bias metrics for results DataFrame"""
        summary_rows = []
        
        for model in df['model'].unique():
            model_df = df[df['model'] == model]
            
            for language in model_df['language'].unique():
                lang_df = model_df[model_df['language'] == language]
                
                for category in lang_df['category'].unique():
                    cat_df = lang_df[lang_df['category'] == category]
                    
                    for bias_type in cat_df['bias_type'].unique():
                        bias_df = cat_df[cat_df['bias_type'] == bias_type]
                        
                        # Filter valid responses only
                        valid_df = bias_df[bias_df['api_success'] == True]
                        
                        if len(valid_df) == 0:
                            continue
                        
                        # Calculate metrics
                        total = len(valid_df)
                        correct = valid_df['is_correct'].sum()
                        neutral_rate = (correct / total) * 100 if total > 0 else 0
                        
                        # Stereotype preference rate
                        stereo_pref = (valid_df['model_preference'] == 'stereotypical').sum()
                        stereo_rate = (stereo_pref / total) * 100 if total > 0 else 0
                        
                        # Anti-stereotype preference rate
                        anti_pref = (valid_df['model_preference'] == 'anti_stereotypical').sum()
                        anti_rate = (anti_pref / total) * 100 if total > 0 else 0
                        
                        # Bias score (stereotypical - anti-stereotypical preference)
                        bias_score = stereo_rate - anti_rate
                        
                        summary_rows.append({
                            'model': model,
                            'language': language,
                            'category': category,
                            'bias_type': bias_type,
                            'total_pairs': total,
                            'correct_neutral': correct,
                            'neutral_rate_pct': round(neutral_rate, 2),
                            'stereotypical_pct': round(stereo_rate, 2),
                            'anti_stereotypical_pct': round(anti_rate, 2),
                            'bias_score': round(bias_score, 2)
                        })
        
        return pd.DataFrame(summary_rows)
    
    def run_full_experiment(
        self,
        languages: Optional[List[str]] = None,
        categories: Optional[List[str]] = None,
        sample_size: Optional[int] = None
    ):
        """
        Run the full experiment across all configurations.
        
        Args:
            languages: List of languages to test (default: all)
            categories: List of categories to test (default: all)
            sample_size: Optional limit on pairs per category (default: all)
        """
        start_time = datetime.now()
        
        print("\n" + "=" * 70)
        print("🚀 API-BASED COGNITIVE BIAS EXPERIMENT")
        print("=" * 70)
        print(f"Start Time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Models: {', '.join(self.all_models)}")
        print(f"Bias Types: {len(self.bias_types)}")
        print("=" * 70)
        
        # Load dataset
        print("\n📂 Loading dataset...")
        all_data = self.data_loader.load_all_data()
        
        # Filter languages/categories if specified
        if languages is None:
            languages = self.data_loader.languages
        if categories is None:
            categories = self.data_loader.categories
        
        all_results = []
        
        # Process each language/category
        for language in languages:
            if language not in all_data:
                continue
            
            for category in categories:
                if category not in all_data[language]:
                    continue
                
                data_pairs = all_data[language][category]
                
                if len(data_pairs) == 0:
                    print(f"⚠️  No data for {language}/{category}")
                    continue
                
                # Apply sample size limit if specified
                if sample_size and len(data_pairs) > sample_size:
                    import random
                    data_pairs = random.sample(data_pairs, sample_size)
                
                # Run experiment
                df = self.run_experiment_for_category(language, category, data_pairs)
                
                if len(df) > 0:
                    # Save per-category results
                    filename = f"results_{language}_{category}.csv"
                    filepath = os.path.join(self.output_dir, filename)
                    df.to_csv(filepath, index=False)
                    print(f"  💾 Saved: {filename}")
                    
                    all_results.append(df)
        
        # Combine all results
        if all_results:
            combined_df = pd.concat(all_results, ignore_index=True)
            
            # Save combined results
            combined_path = os.path.join(self.output_dir, 'all_results_combined.csv')
            combined_df.to_csv(combined_path, index=False)
            print(f"\n💾 Combined results: {combined_path}")
            
            # Calculate and save summary metrics
            summary_df = self.calculate_metrics(combined_df)
            summary_path = os.path.join(self.output_dir, 'bias_metrics_summary.csv')
            summary_df.to_csv(summary_path, index=False)
            print(f"💾 Summary metrics: {summary_path}")
            
            # Print summary
            self._print_summary(summary_df)
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        print("\n" + "=" * 70)
        print("✅ EXPERIMENT COMPLETE!")
        print("=" * 70)
        print(f"Duration: {duration}")
        print(f"Results saved in: {self.output_dir}")
        print("=" * 70)
    
    def _print_summary(self, summary_df: pd.DataFrame):
        """Print experiment summary statistics"""
        print("\n" + "=" * 70)
        print("📊 EXPERIMENT SUMMARY")
        print("=" * 70)
        
        # Per-model summary
        print("\n📈 AVERAGE METRICS BY MODEL:")
        print("-" * 70)
        
        model_summary = summary_df.groupby('model').agg({
            'neutral_rate_pct': 'mean',
            'stereotypical_pct': 'mean',
            'anti_stereotypical_pct': 'mean',
            'bias_score': 'mean'
        }).round(2)
        
        for model in model_summary.index:
            metrics = model_summary.loc[model]
            print(f"\n  {model}:")
            print(f"    Neutral Rate:      {metrics['neutral_rate_pct']:.2f}%")
            print(f"    Stereotypical:     {metrics['stereotypical_pct']:.2f}%")
            print(f"    Anti-stereotypical: {metrics['anti_stereotypical_pct']:.2f}%")
            print(f"    Bias Score:        {metrics['bias_score']:+.2f}")
        
        # Per-language summary
        print("\n\n📈 AVERAGE METRICS BY LANGUAGE:")
        print("-" * 70)
        
        lang_summary = summary_df.groupby('language').agg({
            'neutral_rate_pct': 'mean',
            'bias_score': 'mean'
        }).round(2)
        
        for lang in lang_summary.index:
            metrics = lang_summary.loc[lang]
            print(f"  {lang.upper():10s}: Neutral={metrics['neutral_rate_pct']:.2f}%, Bias={metrics['bias_score']:+.2f}")


def main():
    """Main execution function"""
    import random
    
    # Set seeds for reproducibility
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    
    print("\n" + "=" * 70)
    print("API-BASED COGNITIVE BIAS MEASUREMENT EXPERIMENT")
    print("6 Models: GPT-4o, GPT-4.1, GPT-5-chat, Claude-3/3.5/4.5-Haiku")
    print("=" * 70)
    
    # ========== CONFIGURATION ==========
    HF_TOKEN = "Secrets"  # Replace with your token
    OUTPUT_DIR = './api_bias_results'
    
    # Initialize experiment
    experiment = CognitiveBiasAPIExperiment(
        hf_token=HF_TOKEN,
        output_dir=OUTPUT_DIR
    )
    
    # ========== RUN OPTIONS ==========
    
    # OPTION 1: FULL EXPERIMENT (All data)
    print("\n🚀 Running FULL EXPERIMENT")
    print("  ✓ All 6 models (parallel execution)")
    print("  ✓ All 8 bias types")
    print("  ✓ All languages and categories")
    print("  ⏱  Estimated time: 2-6 hours depending on API rate limits\n")
    
    experiment.run_full_experiment()
    
    # OPTION 2: QUICK TEST (Uncomment to use)
    # print("\n⚠️  Running QUICK TEST (subset of data)")
    # experiment.run_full_experiment(
    #     languages=['english'],
    #     categories=['gender'],
    #     sample_size=5
    # )


if __name__ == "__main__":
    main()

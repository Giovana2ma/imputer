
import pandas as pd
import numpy as np
import re
from scipy import stats
import scikit_posthocs as sp

def parse_latex_table(filepath):
    """
    Parses the LaTeX table to extract comparison data.
    Returns a DataFrame where rows are (dataset, ratio) and columns are algorithms.
    """
    data = []
    datasets = []
    
    current_dataset = None
    
    # Algo names based on the header provided in the user prompt:
    # & Algo & mean & median & knn & mice & svd & gp \\
    columns = ['mean', 'median', 'knn', 'mice', 'svd', 'gp']
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        
        # Skip rules and header
        if line.startswith('\\') and not line.startswith('\\multirow'):
            continue
        if 'Algo' in line:
            continue
            
        # Parse Dataset Name (Handling Multirow)
        if '\\multirow' in line:
            # Extract dataset name: \multirow[t]{3}{*}{australian_credit}
            match = re.search(r'\\multirow.*\{(\w+)\}', line)
            if match:
                current_dataset = match.group(1)
        
        # Split by &
        parts = line.split('&')
        
        # Clean parts
        parts = [p.strip() for p in parts]
        
        # Need at least enough parts for the algos + ratio + dataset column possibility
        if len(parts) < len(columns) + 1:
            continue
            
        # Determine where the data starts
        # If line had multirow, parsing is tricky because split('&') treats the multirow definition as the first column
        # \multirow... & 0.1000 & val & val ...
        # If line is continuation:
        # & 0.2000 & val & val ...
        
        # Find the ratio column (usually look for a float)
        ratio = None
        data_start_idx = -1
        
        for i, p in enumerate(parts):
            try:
                # Try to clean ratio string
                # e.g. "0.100000" or "\multirow..."
                clean_p = p.replace('\\', '').strip()
                val = float(clean_p)
                if val <= 1.0 and val > 0.0: # Assumption for ratio
                    ratio = val
                    data_start_idx = i + 1
                    break
            except ValueError:
                continue
                
        if ratio is not None and data_start_idx != -1 and current_dataset is not None:
            row_vals = []
            
            # Extract expected algos
            # Ensure we have enough parts
            current_blobs = parts[data_start_idx:]
            
            # Sometimes the last part has \\ at the end
            if len(current_blobs) > 0:
                current_blobs[-1] = current_blobs[-1].replace(r'\\', '')
            
            # We expect 6 algorithms
            # Take the first 6 blobs found, or match columns
            alg_vals = []
            for blob in current_blobs:
                if not blob.strip(): continue
                # format: 0.851 $\pm$ 0.030
                # Extract mean
                # Remove latex math $
                blob = blob.replace('$', '')
                
                # Split by \pm
                if r'\pm' in blob:
                    mean_str = blob.split(r'\pm')[0].strip()
                    try:
                        alg_vals.append(float(mean_str))
                    except ValueError:
                        pass
            
            if len(alg_vals) == len(columns):
                row_dict = {
                    'dataset': current_dataset,
                    'ratio': ratio,
                }
                for col, val in zip(columns, alg_vals):
                    row_dict[col] = val
                data.append(row_dict)

    return pd.DataFrame(data)

def run_tests(df):
    print("Loaded Data Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    
    # Prepare data matrix for Friedman
    # Rows: Subjects/Datasets+Ratios
    # Cols: Treatments/Algorithms
    
    algo_cols = ['mean', 'median', 'knn', 'mice', 'svd', 'gp']
    data_matrix = df[algo_cols].values
    
    # 1. Friedman Test
    # Tests the null hypothesis that equality of medians between the columns (groups)
    stat, p = stats.friedmanchisquare(*[data_matrix[:, i] for i in range(data_matrix.shape[1])])
    
    print("\n" + "="*40)
    print("Friedman Test")
    print("="*40)
    print(f"Statistic: {stat:.4f}")
    print(f"p-value: {p:.4e}")
    
    if p < 0.05:
        print("Result: Significant difference found between algorithms (p < 0.05).")
        
        # 2. Average Ranks
        # Rank data along axis 1 (rows), then mean across axis 0 (datasets)
        # Higher score is better? Yes, F1 score.
        # Friedman ranks: Lower rank is usually "lower value".
        # scipy rankdata assigns 1 to smallest value. 
        # But we want 1 to be the "best" (highest F1).
        # So we rank (-data).
        
        ranks = np.array([stats.rankdata(-row) for row in data_matrix])
        mean_ranks = np.mean(ranks, axis=0)
        
        rank_df = pd.DataFrame({
            'Algorithm': algo_cols,
            'Mean Rank': mean_ranks
        }).sort_values('Mean Rank')
        
        print("\n" + "-"*30)
        print("Mean Ranks (Lower is Better)")
        print("-"*30)
        print(rank_df)
        
        # 3. Nemenyi Post-hoc
        print("\n" + "="*40)
        print("Nemenyi Post-hoc Test")
        print("="*40)
        
        # sp.posthoc_nemenyi_friedman takes data in 'melted' format usually, 
        # or matrix with block/group identifiers.
        # Actually sp.posthoc_nemenyi_friedman(a) where a is the data matrix 
        # (samples x groups) is valid? 
        # Documentation says: "a : array_like or pandas DataFrame"
        
        nemenyi = sp.posthoc_nemenyi_friedman(data_matrix)
        
        # Rename index/columns
        col_map = {i: c for i, c in enumerate(algo_cols)}
        nemenyi.rename(index=col_map, columns=col_map, inplace=True)
        
        print(nemenyi)
        
        # Highlight significant differences
        print("\nSignificant Pairwise Differences (p < 0.05):")
        found_sig = False
        algos = list(nemenyi.columns)
        for i in range(len(algos)):
            for j in range(i+1, len(algos)):
                p_val = nemenyi.iloc[i, j]
                if p_val < 0.05:
                    print(f"{algos[i]} vs {algos[j]}: p={p_val:.4f}")
                    found_sig = True
        
        if not found_sig:
            print("None found despite Friedman significance.")

        # 4. Wilcoxon Signed-Rank Test (Pairwise)
        print("\n" + "="*40)
        print("Wilcoxon Signed-Rank Test (Pairwise)")
        print("="*40)
        
        wilcoxon_results = []
        for i in range(len(algo_cols)):
            for j in range(i+1, len(algo_cols)):
                algo1 = algo_cols[i]
                algo2 = algo_cols[j]
                
                # Perform Wilcoxon test on the samples
                try:
                    stat, p_val = stats.wilcoxon(df[algo1], df[algo2])
                    wilcoxon_results.append({
                        'Algo1': algo1,
                        'Algo2': algo2,
                        'p-value': p_val
                    })
                except Exception as e:
                    print(f"Error comparing {algo1} vs {algo2}: {e}")

        # Sort by p-value
        w_df = pd.DataFrame(wilcoxon_results).sort_values('p-value')
        
        print(w_df)
        
        print("\nSignificant Wilcoxon Differences (p < 0.05):")
        for _, row in w_df.iterrows():
            if row['p-value'] < 0.05:
                print(f"{row['Algo1']} vs {row['Algo2']}: p={row['p-value']:.4e}")

    else:
        print("Result: No significant difference found between algorithms.")

if __name__ == "__main__":
    file_path = "f1_score_summary_table.tex"
    try:
        df = parse_latex_table(file_path)
        if df.empty:
            print("Error: Parsed DataFrame is empty. Check file format.")
        else:
            run_tests(df)
    except Exception as e:
        print(f"An error occurred: {e}")

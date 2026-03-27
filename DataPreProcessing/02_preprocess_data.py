"""

This file loads the merged CSV file, identifies missing values using the data guide,
removes columns with >40% missing values, removes rows with 6+ missing values,
and imputes missing values in remaining rows based on column type.

"""

import pandas as pd
import numpy as np
import os
import sys
# This function loads the data from the guide file to identify the missing values for a column
def load_data_guide(guide_file):

    missing_codes_dict = {}
    
    if not os.path.exists(guide_file):
        print(f"  WARNING: Data guide not found: {guide_file}")
        print("  Using default missing codes: -1, 99")
        return None
    
    try:
        xl_file = pd.ExcelFile(guide_file)
        
        print(f"  - Found {len(xl_file.sheet_names)} sheets in data guide")

        default_missing_codes = [-1, 99, -1.0, 99.0]
        
       
        for sheet_name in xl_file.sheet_names:
            try:
                df_sheet = pd.read_excel(guide_file, sheet_name=sheet_name)
                if 'Attribute' in df_sheet.columns or 'Field' in df_sheet.columns or 'Column' in df_sheet.columns:
                    print(f"    - Processing sheet: {sheet_name}")
            except:
                pass
        
        return default_missing_codes
        
    except Exception as e:
        print(f"  WARNING: Could not read data guide: {str(e)}")
        print("  Using default missing codes: -1, 99")
        return [-1, 99, -1.0, 99.0]

#This function identifies wether a column is : count, numerical, categorical
def identify_column_type(col_name, dtype):
    col_lower = col_name.lower()
    
    if '_count' in col_lower or col_name.endswith('_count'):
        return 'count'
    
    if dtype in ['int64', 'float64', 'Int64', 'Float64']:
        return 'numerical'
    
    return 'categorical'

# This function handles missing values 
def impute_missing_values(df, exclude_from_missing_detection=None):
    """
    Imputes missing values based on column type:
    - Count columns: replace -1 with 0
    - Numerical columns: replace -1 with median
    - Categorical columns: replace -1 with mode

    """
    if exclude_from_missing_detection is None:
        exclude_from_missing_detection = []
    
    df_imputed = df.copy()
    imputation_stats = {
        'count_columns': {'total': 0, 'imputed': 0},
        'numerical_columns': {'total': 0, 'imputed': 0},
        'categorical_columns': {'total': 0, 'imputed': 0}
    }
    
    for col in df.columns:
        if col in exclude_from_missing_detection:
            continue
        
        col_type = identify_column_type(col, df[col].dtype)
        
        missing_mask = pd.Series([False] * len(df))
        
        missing_mask = missing_mask | df[col].isna()
        
        if df[col].dtype in ['int64', 'float64', 'Int64']:
            missing_mask = missing_mask | (df[col] == -1)
        elif df[col].dtype == 'object':
            col_str = df[col].astype(str)
            missing_mask = missing_mask | (col_str == '-1')
        
        missing_count = missing_mask.sum()
        
        if missing_count == 0:
            continue
        
        if col_type == 'count':
            imputation_stats['count_columns']['total'] += 1
            imputation_stats['count_columns']['imputed'] += missing_count

            if df[col].dtype in ['int64', 'float64', 'Int64']:
                df_imputed.loc[missing_mask, col] = 0
            else:
                df_imputed.loc[missing_mask, col] = '0'
        
        elif col_type == 'numerical':
            imputation_stats['numerical_columns']['total'] += 1
            imputation_stats['numerical_columns']['imputed'] += missing_count

            valid_values = df[col][~missing_mask]
            if len(valid_values) > 0:
                median_value = valid_values.median()
                df_imputed.loc[missing_mask, col] = median_value
            else:
                df_imputed.loc[missing_mask, col] = 0
        
        elif col_type == 'categorical':
            imputation_stats['categorical_columns']['total'] += 1
            imputation_stats['categorical_columns']['imputed'] += missing_count

            valid_values = df[col][~missing_mask]
            if len(valid_values) > 0:
                mode_result = valid_values.mode()
                if len(mode_result) > 0:
                    mode_value = mode_result.iloc[0]
                    df_imputed.loc[missing_mask, col] = mode_value
                else:
                    
                    df_imputed.loc[missing_mask, col] = valid_values.value_counts().index[0] if len(valid_values.value_counts()) > 0 else 'unknown'
            else:
                
                if df[col].dtype == 'object':
                    df_imputed.loc[missing_mask, col] = 'unknown'
                else:
                    df_imputed.loc[missing_mask, col] = -1
    
    return df_imputed, imputation_stats

# This function identifies missing values based on common codes from the data guide
def identify_missing_values(df, missing_codes=None):

    if missing_codes is None:
        missing_codes = [-1, 99, -1.0, 99.0]
    
    missing_stats = []
    
    for col in df.columns:
        # Count NaN values
        nan_count = df[col].isna().sum()
        
        # Count missing codes
        code_count = 0
        for code in missing_codes:
            if df[col].dtype == 'object':
                code_count += (df[col].astype(str) == str(code)).sum()
            else:
                try:
                    code_count += (df[col] == code).sum()
                except:
                    pass
        
        total_missing = nan_count + code_count
        missing_pct = (total_missing / len(df)) * 100
        
        missing_stats.append({
            'Column': col,
            'Data_Type': str(df[col].dtype),
            'Total_Missing': total_missing,
            'Missing_Percentage': round(missing_pct, 2),
            'NaN_Count': nan_count,
            'Code_Missing_Count': code_count,
            'Unique_Values': df[col].nunique(),
            'Min_Value': df[col].min() if df[col].dtype in ['int64', 'float64'] else 'N/A',
            'Max_Value': df[col].max() if df[col].dtype in ['int64', 'float64'] else 'N/A'
        })
    
    return pd.DataFrame(missing_stats)


def preprocess_accident_data():
    """
    This is the main preprocessing function that:
    1. Removes columns with >40% missing values
    2. Removes rows with 6+ missing values
    3. Imputes missing values in remaining rows:
       - Count columns: -1 -> 0
       - Numerical columns: -1 -> median
       - Categorical columns: -1 -> mode
    """
    print("=" * 60)
    print("TASK 2: DATA PREPROCESSING")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    preprocessing_dir = os.path.dirname(os.path.abspath(__file__))
    classification_dir = os.path.join(base_dir, "Classification")
    
    input_file = os.path.join(preprocessing_dir, "merged_accidents_data.csv")
    output_file = os.path.join(classification_dir, "cleaned_accidents_data.csv")
    
    os.makedirs(classification_dir, exist_ok=True)
    
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}\nPlease run 01_merge_data.py first!")
    
    print("\nStep 1: Loading merged dataset...")
    print(f"  - Loading from: {input_file}")
    df_original = pd.read_csv(input_file, low_memory=False)
    print(f"  - Dataset shape: {df_original.shape}")
    
    
    print("\nStep 2: Creating working copy of merged data...")
    df = df_original.copy()
    print(f"  - Working copy created !")
    initial_rows = len(df)
    initial_cols = len(df.columns)
    
    # Generating initial statistics
    print("\nStep 3: Initial dataset statistics...")
    print(f"  - Total number of attributes: {initial_cols}")
    print(f"  - Total number of records: {initial_rows:,}")
    print(f"  - Number of distinct accidents (unique collision_index): {df['collision_index'].nunique():,}")
    
    # Identify columns where -1 might be VALID (like coordinates, which can be negative)
    # These columns should NOT have -1 treated as missing
    exclude_from_missing_detection = [
        'location_easting_osgr',  
        'location_northing_osgr',  
        'longitude',  
        'latitude'   
    ]
    
    # Calculate missing values percentage
    print("\nStep 4: Calculating missing value percentage per column...")
    print("  - Missing value code: -1")
    print("  - Checking all columns (excluding coordinate columns where -1 is valid)...")
    
    column_missing_stats = []
    
    for col in df.columns:
        missing_count = 0
        
        
        missing_count += df[col].isna().sum()
        
        
        if col not in exclude_from_missing_detection:
            if df[col].dtype in ['int64', 'float64', 'Int64']:
                
                missing_count += (df[col] == -1).sum()
            elif df[col].dtype == 'object':
                
                col_str = df[col].astype(str)
                missing_count += ((col_str == '-1') | (col_str == '')).sum()
        
        missing_percentage = (missing_count / len(df)) * 100
        
        column_missing_stats.append({
            'Column': col,
            'Missing_Count': missing_count,
            'Missing_Percentage': missing_percentage
        })
        
        if missing_count > 0:
            print(f"    - {col}: {missing_count:,} missing ({missing_percentage:.2f}%)")
    
    missing_stats_df = pd.DataFrame(column_missing_stats)
    
    # Remove columns with >40% missing values
    print("\nStep 5: Removing columns with >40% missing values...")
    columns_to_drop = missing_stats_df[missing_stats_df['Missing_Percentage'] > 40]['Column'].tolist()
    
    # Never drop collision_index because it's the primary key
    protected_columns = ['collision_index']
    
    # Identify target variable for reporting 
    target_col = None
    if 'collision_severity' in df.columns:
        target_col = 'collision_severity'
    elif 'enhanced_severity_collision' in df.columns:
        target_col = 'enhanced_severity_collision'
    elif 'enhanced_collision_severity' in df.columns:
        target_col = 'enhanced_collision_severity'
    
    # Remove protected columns from drop list
    columns_to_drop = [col for col in columns_to_drop if col not in protected_columns]
    
    if len(columns_to_drop) > 0:
        print(f"  - Found {len(columns_to_drop)} columns with >40% missing values:")
        for col in columns_to_drop:
            pct = missing_stats_df[missing_stats_df['Column'] == col]['Missing_Percentage'].values[0]
            print(f"    - {col}: {pct:.2f}% missing")
        
        print(f"\n  - Dropping {len(columns_to_drop)} columns...")
        df = df.drop(columns=columns_to_drop)
        print(f"  - Columns after dropping: {len(df.columns)}")
        print(f"  - Columns removed: {len(columns_to_drop)}")
    else:
        print("  - No columns with >40% missing values found. No columns dropped.")
    
    # Check for rows with missing values AFTER column removal
    print("\nStep 6: Checking for rows with missing values (after column removal)...")
    
    # Calculate missing values per row
    missing_per_row = pd.Series([0] * len(df))
    columns_with_missing = []
    
    print("  - Checking remaining columns for missing values...")
    for col in df.columns:
        col_missing_mask = pd.Series([False] * len(df))
        
        
        col_missing_mask = col_missing_mask | df[col].isna()
        
        
        if col not in exclude_from_missing_detection:
            if df[col].dtype in ['int64', 'float64', 'Int64']:
                
                col_missing_mask = col_missing_mask | (df[col] == -1)
            elif df[col].dtype == 'object':
                
                col_str = df[col].astype(str)
                col_missing_mask = col_missing_mask | (col_str == '-1')
                col_missing_mask = col_missing_mask | (col_str == '')
        
        missing_count = col_missing_mask.sum()
        if missing_count > 0:
            columns_with_missing.append(col)
        
        # Add to per-row missing count
        missing_per_row = missing_per_row + col_missing_mask.astype(int)
    
    # Calculate statistics for rows with at least N missing values
    total_rows = len(df)
    missing_stats_before = {}
    for threshold in range(1, 11):  # 1 to 10
        rows_with_at_least_n = (missing_per_row >= threshold).sum()
        percentage = (rows_with_at_least_n / total_rows) * 100
        missing_stats_before[threshold] = {
            'count': rows_with_at_least_n,
            'percentage': percentage
        }
    
    total_rows_with_missing = missing_stats_before[1]['count']
    missing_percentage = missing_stats_before[1]['percentage']
    
    print(f"\n  - Columns with missing values: {len(columns_with_missing)}")
    print(f"\n" + "=" * 60)
    print(f"  ROWS WITH MISSING VALUES SUMMARY (BEFORE ROW DELETION)")
    print("=" * 60)
    print(f"  - Total rows with at least one missing value: {total_rows_with_missing:,} ({missing_percentage:.2f}%)")
    print(f"  - Rows without missing values: {total_rows - total_rows_with_missing:,} ({100 - missing_percentage:.2f}%)")
    print(f"\n  Detailed statistics:")
    for threshold in range(1, 11):
        stats = missing_stats_before[threshold]
        print(f"    - Rows with at least {threshold:2d} missing value(s): {stats['count']:8,} ({stats['percentage']:6.2f}%)")
    print("=" * 60)
    
    # Remove rows with 6+ missing values
    print("\nStep 7: Removing rows with 6 or more missing values...")
    rows_before_deletion = len(df)
    rows_to_keep = missing_per_row < 6
    df = df[rows_to_keep].copy()
    rows_after_deletion = len(df)
    rows_deleted = rows_before_deletion - rows_after_deletion
    
    print(f"  - Rows before deletion: {rows_before_deletion:,}")
    print(f"  - Rows with 6+ missing values: {rows_deleted:,}")
    print(f"  - Rows after deletion: {rows_after_deletion:,} ({rows_after_deletion/rows_before_deletion*100:.2f}% retained)")
    
    # Recalculate missing_per_row for remaining rows
    missing_per_row = missing_per_row[rows_to_keep].reset_index(drop=True)
    
    # Impute missing values in remaining rows
    print("\nStep 8: Imputing missing values in remaining rows...")
    print("  - Strategy:")
    print("    * Count columns: replace -1 with 0")
    print("    * Numerical columns: replace -1 with median")
    print("    * Categorical/code columns: replace -1 with mode")
    
    df_imputed, imputation_stats = impute_missing_values(df, exclude_from_missing_detection)
    
    print(f"\n  Imputation summary:")
    print(f"    - Count columns processed: {imputation_stats['count_columns']['total']}")
    print(f"      Values imputed: {imputation_stats['count_columns']['imputed']:,}")
    print(f"    - Numerical columns processed: {imputation_stats['numerical_columns']['total']}")
    print(f"      Values imputed: {imputation_stats['numerical_columns']['imputed']:,}")
    print(f"    - Categorical columns processed: {imputation_stats['categorical_columns']['total']}")
    print(f"      Values imputed: {imputation_stats['categorical_columns']['imputed']:,}")
    
    total_imputed = (imputation_stats['count_columns']['imputed'] + 
                     imputation_stats['numerical_columns']['imputed'] + 
                     imputation_stats['categorical_columns']['imputed'])
    print(f"    - Total values imputed: {total_imputed:,}")
    
    df = df_imputed
    
    # Verify no missing values remain and show final statistics
    print("\nStep 9: Verifying imputation and calculating final statistics...")
    
    # Recalculate missing values per row after imputation
    missing_per_row_after = pd.Series([0] * len(df))
    for col in df.columns:
        col_missing_mask = pd.Series([False] * len(df))
        
        
        col_missing_mask = col_missing_mask | df[col].isna()
        
        
        if col not in exclude_from_missing_detection:
            if df[col].dtype in ['int64', 'float64', 'Int64']:
                
                col_missing_mask = col_missing_mask | (df[col] == -1)
            elif df[col].dtype == 'object':
                
                col_str = df[col].astype(str)
                col_missing_mask = col_missing_mask | (col_str == '-1')
        
        
        missing_per_row_after = missing_per_row_after + col_missing_mask.astype(int)
    
    remaining_missing = missing_per_row_after.sum()
    rows_with_remaining_missing = (missing_per_row_after > 0).sum()
    
    if remaining_missing > 0:
        print(f"  Note: {remaining_missing:,} missing values still remain in {rows_with_remaining_missing:,} rows")
        print(f"  (These are likely in coordinate columns like longitude/latitude)")
        print(f"  These rows will be deleted in the final cleanup step.")
    else:
        print(f"   Verification: No missing values remaining")
    
    # Calculate final statistics before final cleanup
    missing_stats_after = {}
    for threshold in range(1, 11):
        rows_with_at_least_n = (missing_per_row_after >= threshold).sum()
        percentage = (rows_with_at_least_n / len(df)) * 100
        missing_stats_after[threshold] = {
            'count': rows_with_at_least_n,
            'percentage': percentage
        }
    
    print(f"\n" + "=" * 60)
    print(f"  STATISTICS AFTER IMPUTATION (BEFORE FINAL CLEANUP)")
    print("=" * 60)
    print(f"  - Total rows: {len(df):,}")
    print(f"  - Total columns: {len(df.columns)}")
    print(f"  - Rows with missing values: {rows_with_remaining_missing:,} ({rows_with_remaining_missing/len(df)*100:.2f}%)")
    print(f"\n  Missing values per row (after imputation):")
    for threshold in range(1, 11):
        stats = missing_stats_after[threshold]
        print(f"    - Rows with at least {threshold:2d} missing value(s): {stats['count']:8,} ({stats['percentage']:6.2f}%)")
    print("=" * 60)
    
    # Remove columns with -1 values 
    print("\nStep 9.5: Removing columns with -1 values...")
    print("  - Identifying columns that still contain -1 values after imputation")
    
    columns_with_minus_one = []
    for col in df.columns:
        if col in exclude_from_missing_detection:
            continue  # Skip coordinate columns
        
        minus_one_count = 0
        if df[col].dtype in ['int64', 'int32', 'int16', 'int8']:
            minus_one_count = (df[col] == -1).sum()
        elif df[col].dtype in ['float64', 'float32', 'Float64']:
            minus_one_count = ((df[col] == -1) | (df[col] == -1.0)).sum()
        else:
            # For object/string columns
            col_str = df[col].astype(str)
            minus_one_count = (col_str == '-1').sum()
        
        if minus_one_count > 0:
            columns_with_minus_one.append({
                'column': col,
                'count': minus_one_count,
                'percentage': (minus_one_count / len(df)) * 100,
                'dtype': str(df[col].dtype)
            })
    
    cols_deleted_minus_one = 0
    if columns_with_minus_one:
        print(f"  - Found {len(columns_with_minus_one)} columns with -1 values:")
        for col_info in columns_with_minus_one:
            print(f"    - {col_info['column']}: {col_info['count']:,} ({col_info['percentage']:.2f}%) [dtype: {col_info['dtype']}]")
        
        # Delete these columns (except lsoa_of_accident_location which we'll handle separately)
        cols_to_delete = [col_info['column'] for col_info in columns_with_minus_one if col_info['column'] != 'lsoa_of_accident_location']
        
        if cols_to_delete:
            print(f"\n  - Deleting {len(cols_to_delete)} columns with -1 values...")
            df = df.drop(columns=cols_to_delete)
            cols_deleted_minus_one = len(cols_to_delete)
            print(f"  - Columns after deletion: {len(df.columns)}")
            print(f"  - Columns removed: {cols_deleted_minus_one}")
    else:
        print("  - No columns with -1 values found (excluding coordinate columns)")
    
    # Remove rows with -1 in lsoa_of_accident_location
    rows_deleted_lsoa = 0
    if 'lsoa_of_accident_location' in df.columns:
        print("\nStep 9.6: Removing rows with -1 in lsoa_of_accident_location...")
        
        
        lsoa_missing_mask = pd.Series([False] * len(df))
        if df['lsoa_of_accident_location'].dtype == 'object':
            lsoa_missing_mask = (df['lsoa_of_accident_location'].astype(str) == '-1')
        else:
            lsoa_missing_mask = (df['lsoa_of_accident_location'] == -1)
        
        rows_with_lsoa_missing = lsoa_missing_mask.sum()
        
        if rows_with_lsoa_missing > 0:
            print(f"  - Found {rows_with_lsoa_missing:,} rows with -1 in lsoa_of_accident_location")
            rows_before = len(df)
            df = df[~lsoa_missing_mask].copy()
            rows_after = len(df)
            rows_deleted_lsoa = rows_before - rows_after
            
            print(f"  - Rows before deletion: {rows_before:,}")
            print(f"  - Rows deleted: {rows_deleted_lsoa:,}")
            print(f"  - Rows after deletion: {rows_after:,} ({rows_after/rows_before*100:.2f}% retained)")
            
            # Also delete the column itself since we've removed problematic rows
            print(f"  - Also deleting lsoa_of_accident_location column")
            df = df.drop(columns=['lsoa_of_accident_location'])
            cols_deleted_minus_one += 1
        else:
            print(f"  - No rows with -1 in lsoa_of_accident_location found")
            # Still delete the column if it exists (as per user request)
            print(f"  - Deleting lsoa_of_accident_location column")
            df = df.drop(columns=['lsoa_of_accident_location'])
            cols_deleted_minus_one += 1
    else:
        print("\nStep 9.6: lsoa_of_accident_location column not found (may have been deleted earlier)")
    
    # Remove rows with missing values in coordinate columns
    print("\nStep 10: Removing rows with missing values in coordinate columns...")
    print("  - Checking coordinate columns for missing values after imputation")
    
    
    coordinate_columns = [
        'location_easting_osgr',
        'location_northing_osgr', 
        'longitude',
        'latitude'
    ]
    
    # Find which coordinate columns exist in the dataframe
    existing_coord_cols = [col for col in coordinate_columns if col in df.columns]
    
    if existing_coord_cols:
        print(f"  - Found {len(existing_coord_cols)} coordinate columns: {', '.join(existing_coord_cols)}")
        
        # Create mask for rows with missing values in ANY coordinate column ( someone please check this )
        rows_with_missing_coords = pd.Series([False] * len(df))
        
        for col in existing_coord_cols:
            col_missing_mask = pd.Series([False] * len(df))
            col_missing_mask = col_missing_mask | df[col].isna()
            
            
            if df[col].dtype in ['int64', 'float64', 'Int64']:
                col_missing_mask = col_missing_mask | (df[col] == -1)
            elif df[col].dtype == 'object':
                col_str = df[col].astype(str)
                col_missing_mask = col_missing_mask | (col_str == '-1')
            
            rows_with_missing_coords = rows_with_missing_coords | col_missing_mask
        
        # Also check for rows with missing values in non-coordinate columns (from earlier calculation)
        rows_with_missing_other = missing_per_row_after > 0
        
        # Combine: delete rows with missing values in coordinate columns OR other columns
        rows_to_delete = rows_with_missing_coords | rows_with_missing_other
        rows_to_keep_final = ~rows_to_delete
        
        rows_before_final_cleanup = len(df)
        df_final = df.loc[rows_to_keep_final].copy()
        rows_after_final_cleanup = len(df_final)
        rows_deleted_final = rows_before_final_cleanup - rows_after_final_cleanup
        
        coord_missing_count = rows_with_missing_coords.sum()
        other_missing_count = rows_with_missing_other.sum()
        
        print(f"  - Rows before final cleanup: {rows_before_final_cleanup:,}")
        print(f"  - Rows with missing values in coordinate columns: {coord_missing_count:,}")
        print(f"  - Rows with missing values in other columns: {other_missing_count:,}")
        print(f"  - Total rows to delete: {rows_deleted_final:,}")
        print(f"  - Rows after final cleanup: {rows_after_final_cleanup:,} ({rows_after_final_cleanup/rows_before_final_cleanup*100:.2f}% retained)")
    else:
        print(f"  - No coordinate columns found in dataset")
        # Just delete rows with missing values in other columns
        rows_before_final_cleanup = len(df)
        rows_to_keep_final = missing_per_row_after == 0
        df_final = df.loc[rows_to_keep_final].copy()
        rows_after_final_cleanup = len(df_final)
        rows_deleted_final = rows_before_final_cleanup - rows_after_final_cleanup
        
        print(f"  - Rows before final cleanup: {rows_before_final_cleanup:,}")
        print(f"  - Rows with remaining missing values: {rows_deleted_final:,}")
        print(f"  - Rows after final cleanup: {rows_after_final_cleanup:,} ({rows_after_final_cleanup/rows_before_final_cleanup*100:.2f}% retained)")
    
    df = df_final
    
    # Verify no missing values remain (checking all columns including coordinates)
    missing_per_row_final = pd.Series([0] * len(df))
    for col in df.columns:
        col_missing_mask = pd.Series([False] * len(df))
        col_missing_mask = col_missing_mask | df[col].isna()
        
        # Check for -1 in ALL columns (including coordinate columns)
        if df[col].dtype in ['int64', 'float64', 'Int64']:
            col_missing_mask = col_missing_mask | (df[col] == -1)
        elif df[col].dtype == 'object':
            col_str = df[col].astype(str)
            col_missing_mask = col_missing_mask | (col_str == '-1')
        
        missing_per_row_final = missing_per_row_final + col_missing_mask.astype(int)
    
    final_missing = missing_per_row_final.sum()
    if final_missing == 0:
        print(f"   Verification: No missing values remaining in final dataset")
    else:
        print(f"  WARNING: {final_missing:,} missing values still remain (this should not happen)")
    
    # Calculate final statistics
    missing_stats_final = {}
    for threshold in range(1, 11):
        rows_with_at_least_n = (missing_per_row_final >= threshold).sum()
        percentage = (rows_with_at_least_n / len(df)) * 100 if len(df) > 0 else 0
        missing_stats_final[threshold] = {
            'count': rows_with_at_least_n,
            'percentage': percentage
        }
    
    print(f"\n" + "=" * 60)
    print(f"  FINAL STATISTICS (AFTER ALL CLEANUP)")
    print("=" * 60)
    print(f"  - Total rows: {len(df):,}")
    print(f"  - Total columns: {len(df.columns)}")
    print(f"  - Rows with missing values: {(missing_per_row_final > 0).sum():,} ({(missing_per_row_final > 0).sum()/len(df)*100:.2f}%)")
    print(f"\n  Missing values per row (final):")
    for threshold in range(1, 11):
        stats = missing_stats_final[threshold]
        print(f"    - Rows with at least {threshold:2d} missing value(s): {stats['count']:8,} ({stats['percentage']:6.2f}%)")
    print("=" * 60)
    
    # Show target variable distribution (if it still exists)
    if target_col and target_col in df.columns:
        print(f"\n  Target variable ({target_col}) distribution:")
        target_dist = df[target_col].value_counts().sort_index()
        print(target_dist.to_string())
        target_missing = (df[target_col] == -1) | (df[target_col].isna())
        target_missing_count = target_missing.sum()
        if target_missing_count > 0:
            target_missing_pct = (target_missing_count / len(df)) * 100
            print(f"  - Rows with missing target ({target_col} = -1 or NaN): {target_missing_count:,} ({target_missing_pct:.2f}%)")
        else:
            print(f"   No missing values in target variable")
    elif target_col:
        print(f"\n  WARNING: Target variable ({target_col}) was removed due to >40% missing values")
    
    # Save cleaned dataset
    print(f"\nStep 11: Saving cleaned dataset...")
    print(f"  - Saving to: {output_file}")
    try:
        df.to_csv(output_file, index=False)
        print(f"  - File saved successfully!")
        print(f"  - Final dataset shape: {df.shape}")
        print(f"  - Original merged file unchanged: {input_file}")
    except PermissionError:
        print(f"\n  ERROR: Permission denied - Cannot save file!")
        print(f"  The file '{output_file}' is likely open in another program.")
        print(f"  Please close the file (Excel, Notepad, etc.) and run the script again.")
        print(f"\n  Dataset statistics (ready to save):")
        print(f"    - Final dataset shape: {df.shape}")
        print(f"    - Total rows: {len(df):,}")
        print(f"    - Total columns: {len(df.columns)}")
        raise
    except Exception as e:
        print(f"\n  ERROR: Failed to save file!")
        print(f"  Error: {str(e)}")
        print(f"\n  Dataset statistics (ready to save):")
        print(f"    - Final dataset shape: {df.shape}")
        print(f"    - Total rows: {len(df):,}")
        print(f"    - Total columns: {len(df.columns)}")
        raise
    
    # Summary
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\nSummary:")
    print(f"  - Original records: {initial_rows:,}")
    print(f"  - Original columns: {initial_cols}")
    print(f"  - Columns removed (>40% missing): {len(columns_to_drop)}")
    print(f"  - Columns removed (with -1 values): {cols_deleted_minus_one}")
    print(f"  - Columns after all removals: {len(df.columns)}")
    print(f"  - Rows removed (6+ missing values): {rows_deleted:,}")
    print(f"  - Rows removed (lsoa_of_accident_location with -1): {rows_deleted_lsoa:,}")
    print(f"  - Rows removed (final cleanup): {rows_deleted_final:,}")
    print(f"  - Final columns: {len(df.columns)}")
    print(f"  - Final records: {len(df):,}")
    print(f"  - Data retention: {len(df)/initial_rows*100:.2f}%")
    print(f"\n  Imputation summary:")
    print(f"    - Count columns: {imputation_stats['count_columns']['imputed']:,} values imputed")
    print(f"    - Numerical columns: {imputation_stats['numerical_columns']['imputed']:,} values imputed")
    print(f"    - Categorical columns: {imputation_stats['categorical_columns']['imputed']:,} values imputed")
    print(f"    - Total values imputed: {total_imputed:,}")
    print(f"\n  Final missing values statistics:")
    print(f"    - Rows with at least  1 missing value: {missing_stats_final[1]['count']:8,} ({missing_stats_final[1]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  2 missing values: {missing_stats_final[2]['count']:8,} ({missing_stats_final[2]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  3 missing values: {missing_stats_final[3]['count']:8,} ({missing_stats_final[3]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  4 missing values: {missing_stats_final[4]['count']:8,} ({missing_stats_final[4]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  5 missing values: {missing_stats_final[5]['count']:8,} ({missing_stats_final[5]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  6 missing values: {missing_stats_final[6]['count']:8,} ({missing_stats_final[6]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  7 missing values: {missing_stats_final[7]['count']:8,} ({missing_stats_final[7]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  8 missing values: {missing_stats_final[8]['count']:8,} ({missing_stats_final[8]['percentage']:6.2f}%)")
    print(f"    - Rows with at least  9 missing values: {missing_stats_final[9]['count']:8,} ({missing_stats_final[9]['percentage']:6.2f}%)")
    print(f"    - Rows with at least 10 missing values: {missing_stats_final[10]['count']:8,} ({missing_stats_final[10]['percentage']:6.2f}%)")
    print(f"\n  - Output file: {output_file}")
    print(f"  - Original merged file: {input_file} (unchanged)")
    print("=" * 60)
    
    return df

if __name__ == "__main__":
    try:
        cleaned_data = preprocess_accident_data()
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

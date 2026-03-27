"""
This file is made to merge the data from 3 different files into 1 file.

The data is loaded from the folder named "last 5 years dataset" and is provided in 3 CSV files: 
    - Collisions file: has 44 columns ( attributes ) holds information about the collision. 
    coordinates of collision, date, area, police presence, collision_severity ( target class ) etc..

    - Casualties file: has 23 columns holds information about the casualties involved in the accidents
    age, sex, pedestrian location etc..

    - Vehicles file: has 32 columns holds information about vehicles involved in teh accidents 
    vehicle age, speed, position etc..

This file takes the three files and merges them into a single file with 503475 rows
each row represents a collision 

It also adds some columns derived from the casualties and vehicles files to make the classification algorithm
faster by grouping some values if several casualties/vehicles are involved in a single accident 
It adds features like 
                    vehicle_type_pedal_cycle_count, casualty_type_pedestrian_count, 
                    age_of_driver_mean, age_of_driver_min, age_of_driver_max
                    any_vehicle_towing, any_escooter_involved etc..

                    

"""

import pandas as pd
import numpy as np
import os
import sys
import time


def clean_missing_values(df):
    df = df.copy()
    missing_codes = [-1]
    
    for col in df.columns:
        if df[col].dtype in ['int64', 'float64', 'Int64']:
            df[col] = df[col].replace(missing_codes, np.nan)
    
    return df

# This function calculates the mode ignoring the nan values
def safe_mode(series):

    mode_result = series.mode()
    return mode_result[0] if len(mode_result) > 0 else np.nan

# This function aggregates data from the vehicles file
def aggregate_vehicle_data(df_vehicle, df_collision):
    print("\n" + "=" * 60)
    print("AGGREGATING VEHICLE DATA")
    print("=" * 60)
    
    # Here we just remove duplicates
    print("\nStep 1: Removing duplicate columns from vehicle file...")
    duplicate_cols = ['collision_year', 'collision_ref_no']
    cols_to_drop = [col for col in duplicate_cols if col in df_vehicle.columns]
    if cols_to_drop:
        print(f"  - Dropping columns: {cols_to_drop}")
        df_vehicle = df_vehicle.drop(columns=cols_to_drop)
    else:
        print("  - No duplicate columns found to drop")
    
    # Keep vehicle_reference because we will need it to match causaulties
    if 'vehicle_reference' not in df_vehicle.columns:
        print("  WARNING: vehicle_reference not found in vehicle file!")
    
    print(f"  - Vehicle data shape after dropping duplicates: {df_vehicle.shape}")
    
    
    print("\nStep 2: Cleaning missing values...")
    df_vehicle = clean_missing_values(df_vehicle)
    
    
    print("\nStep 3: Grouping by collision_index...")
    grouped = df_vehicle.groupby('collision_index')
    
    
    base_index = df_collision['collision_index'].unique()
    base_index = pd.Index(sorted(base_index), name='collision_index')
    
   
    print("\nStep 4: Building aggregated features...")
    result_dict = {}
    
    # Total vehicles
    if 'vehicle_reference' in df_vehicle.columns:
        total_vehicles = grouped['vehicle_reference'].nunique()
        result_dict['total_vehicles'] = total_vehicles.reindex(base_index, fill_value=0)
    
    # Vehicle type counts
    if 'vehicle_type' in df_vehicle.columns:
        print("  - Aggregating vehicle_type counts...")
        vehicle_type_counts = df_vehicle.groupby(['collision_index', 'vehicle_type']).size().unstack(fill_value=0)
        vehicle_type_counts = vehicle_type_counts.reindex(base_index, fill_value=0)
        
        # Map to required column names
        type_mapping = {
            1: 'vehicle_type_pedal_cycle_count',
            2: 'vehicle_type_motorcycle_50cc_count',
            3: 'vehicle_type_motorcycle_125cc_count',
            4: 'vehicle_type_motorcycle_over125_count',
            5: 'vehicle_type_motorcycle_over500cc_count',
            8: 'vehicle_type_taxi_count',
            9: 'vehicle_type_car_count',
            10: 'vehicle_type_minibus_count',
            11: 'vehicle_type_bus_coach_count',
            16: 'vehicle_type_horse_count',
            17: 'vehicle_type_agricultural_count',
            18: 'vehicle_type_tram_count',
            19: 'vehicle_type_van_count',
            20: 'vehicle_type_goods_medium_count',
            21: 'vehicle_type_goods_heavy_count',
            22: 'vehicle_type_mobility_scooter_count',
            23: 'vehicle_type_electric_motorcycle_count',
            90: 'vehicle_type_other_count'
        }
        
        # Rename existing columns
        for code, name in type_mapping.items():
            if code in vehicle_type_counts.columns:
                result_dict[name] = vehicle_type_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        # Unknown count 
        unknown_codes = [97, 98, 99] + list(range(103, 114))
        unknown_cols = [c for c in unknown_codes if c in vehicle_type_counts.columns]
        if unknown_cols:
            result_dict['vehicle_type_unknown_count'] = vehicle_type_counts[unknown_cols].sum(axis=1)
        else:
            result_dict['vehicle_type_unknown_count'] = pd.Series(0, index=base_index)
    
    # Binary flags
    if 'towing_and_articulation' in df_vehicle.columns:
        flag_series = grouped['towing_and_articulation'].apply(lambda x: int((x != 0).any()))
        result_dict['any_vehicle_towing'] = flag_series.reindex(base_index, fill_value=0)
    if 'skidding_and_overturning' in df_vehicle.columns:
        flag_series = grouped['skidding_and_overturning'].apply(lambda x: int((x != 0).any()))
        result_dict['any_vehicle_skidded_overturned'] = flag_series.reindex(base_index, fill_value=0)
    if 'hit_object_in_carriageway' in df_vehicle.columns:
        flag_series = grouped['hit_object_in_carriageway'].apply(lambda x: int((x != 0).any()))
        result_dict['any_vehicle_hit_object_in_carriageway'] = flag_series.reindex(base_index, fill_value=0)
    if 'hit_object_off_carriageway' in df_vehicle.columns:
        flag_series = grouped['hit_object_off_carriageway'].apply(lambda x: int((x != 0).any()))
        result_dict['any_vehicle_hit_object_off_carriageway'] = flag_series.reindex(base_index, fill_value=0)
    if 'vehicle_leaving_carriageway' in df_vehicle.columns:
        flag_series = grouped['vehicle_leaving_carriageway'].apply(lambda x: int((x != 0).any()))
        result_dict['any_vehicle_left_carriageway'] = flag_series.reindex(base_index, fill_value=0)
    if 'vehicle_left_hand_drive' in df_vehicle.columns:
        count_series = grouped['vehicle_left_hand_drive'].apply(lambda x: (x == 2).sum())
        result_dict['left_hand_drive_count'] = count_series.reindex(base_index, fill_value=0)
    if 'escooter_flag' in df_vehicle.columns:
        flag_series = grouped['escooter_flag'].apply(lambda x: int((x == 1).any()))
        result_dict['any_escooter_involved'] = flag_series.reindex(base_index, fill_value=0)
    
    # Manoeuvre counts 
    if 'vehicle_manoeuvre' in df_vehicle.columns:
        print("  - Aggregating vehicle_manoeuvre counts...")
        manoeuvre_counts = df_vehicle.groupby(['collision_index', 'vehicle_manoeuvre']).size().unstack(fill_value=0)
        manoeuvre_counts = manoeuvre_counts.reindex(base_index, fill_value=0)
        
        manoeuvre_mapping = {
            1: 'vehicle_manoeuvre_reversing_count',
            2: 'vehicle_manoeuvre_parked_count',
            3: 'vehicle_manoeuvre_waiting_count',
            4: 'vehicle_manoeuvre_slowing_count',
            5: 'vehicle_manoeuvre_moving_off_count',
            6: 'vehicle_manoeuvre_u_turn_count',
            7: 'vehicle_manoeuvre_turning_right_count',
            8: 'vehicle_manoeuvre_turning_left_count',
            9: 'vehicle_manoeuvre_changing_lane_left_count',
            10: 'vehicle_manoeuvre_changing_lane_right_count',
            11: 'vehicle_manoeuvre_overtaking_moving_count',
            12: 'vehicle_manoeuvre_overtaking_static_count',
            18: 'vehicle_manoeuvre_going_ahead_other_count'
        }
        
        for code, name in manoeuvre_mapping.items():
            if code in manoeuvre_counts.columns:
                result_dict[name] = manoeuvre_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        
        mode_series = grouped['vehicle_manoeuvre'].apply(safe_mode)
        result_dict['vehicle_manoeuvre_most_common'] = mode_series.reindex(base_index).fillna(-1)
    
    # Junction location counts
    if 'junction_location' in df_vehicle.columns:
        print("  - Aggregating junction_location counts...")
        junction_counts = df_vehicle.groupby(['collision_index', 'junction_location']).size().unstack(fill_value=0)
        junction_counts = junction_counts.reindex(base_index, fill_value=0)
        
        junction_mapping = {
            0: 'junction_location_not_at_junction_count',
            1: 'junction_location_approaching_count',
            2: 'junction_location_leaving_count',
            3: 'junction_location_entering_count',
            5: 'junction_location_waiting_count',
            6: 'junction_location_mid_junction_count',
            7: 'junction_location_entering_main_count',
            8: 'junction_location_entering_exit_count'
        }
        
        for code, name in junction_mapping.items():
            if code in junction_counts.columns:
                result_dict[name] = junction_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
    
    # First point of impact 
    if 'first_point_of_impact' in df_vehicle.columns:
        print("  - Aggregating first_point_of_impact counts...")
        impact_counts = df_vehicle.groupby(['collision_index', 'first_point_of_impact']).size().unstack(fill_value=0)
        impact_counts = impact_counts.reindex(base_index, fill_value=0)
        
        impact_mapping = {
            1: 'first_point_impact_front_count',
            2: 'first_point_impact_back_count',
            3: 'first_point_impact_offside_count',
            4: 'first_point_impact_nearside_count'
        }
        
        for code, name in impact_mapping.items():
            if code in impact_counts.columns:
                result_dict[name] = impact_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        
        mode_series = grouped['first_point_of_impact'].apply(safe_mode)
        result_dict['first_point_impact_mode'] = mode_series.reindex(base_index).fillna(0)
    
    # Journey purpose counts 
    if 'journey_purpose_of_driver' in df_vehicle.columns:
        print("  - Aggregating journey_purpose_of_driver counts...")
        journey_counts = df_vehicle.groupby(['collision_index', 'journey_purpose_of_driver']).size().unstack(fill_value=0)
        journey_counts = journey_counts.reindex(base_index, fill_value=0)
        
        journey_mapping = {
            1: 'journey_purpose_work_count',
            2: 'journey_purpose_commute_count',
            3: 'journey_purpose_pupil_count',
            6: 'journey_purpose_other_count'
        }
        
        for code, name in journey_mapping.items():
            if code in journey_counts.columns:
                result_dict[name] = journey_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        # Here handle not known counts
        if 15 in journey_counts.columns:
            result_dict['journey_purpose_notknown_count'] = journey_counts[15]
        else:
            result_dict['journey_purpose_notknown_count'] = pd.Series(0, index=base_index)
    
    # Sex of driver counts 
    if 'sex_of_driver' in df_vehicle.columns:
        print("  - Aggregating sex_of_driver counts...")
        sex_counts = df_vehicle.groupby(['collision_index', 'sex_of_driver']).size().unstack(fill_value=0)
        sex_counts = sex_counts.reindex(base_index, fill_value=0)
        
        sex_mapping = {
            1: 'sex_of_driver_male_count',
            2: 'sex_of_driver_female_count',
            3: 'sex_of_driver_unknown_count'
        }
        
        for code, name in sex_mapping.items():
            if code in sex_counts.columns:
                result_dict[name] = sex_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
    
    
    print("  - Aggregating numerical statistics...")
    if 'age_of_driver' in df_vehicle.columns:
        # Custom aggregation that returns -1 if ALL values are missing
        def safe_mean(x):
            valid = x.dropna()
            return valid.mean() if len(valid) > 0 else -1
        def safe_min(x):
            valid = x.dropna()
            return valid.min() if len(valid) > 0 else -1
        def safe_max(x):
            valid = x.dropna()
            return valid.max() if len(valid) > 0 else -1
        def safe_std(x):
            valid = x.dropna()
            return valid.std() if len(valid) > 0 else -1
        
        age_mean = grouped['age_of_driver'].apply(safe_mean)
        age_min = grouped['age_of_driver'].apply(safe_min)
        age_max = grouped['age_of_driver'].apply(safe_max)
        age_std = grouped['age_of_driver'].apply(safe_std)
        
        result_dict['age_of_driver_mean'] = age_mean.reindex(base_index, fill_value=-1)
        result_dict['age_of_driver_min'] = age_min.reindex(base_index, fill_value=-1)
        result_dict['age_of_driver_max'] = age_max.reindex(base_index, fill_value=-1)
        result_dict['age_of_driver_std'] = age_std.reindex(base_index, fill_value=-1)
    
    if 'age_of_vehicle' in df_vehicle.columns:
        def safe_mean(x):
            valid = x.dropna()
            return valid.mean() if len(valid) > 0 else -1
        def safe_min(x):
            valid = x.dropna()
            return valid.min() if len(valid) > 0 else -1
        def safe_max(x):
            valid = x.dropna()
            return valid.max() if len(valid) > 0 else -1
        
        age_mean = grouped['age_of_vehicle'].apply(safe_mean)
        age_min = grouped['age_of_vehicle'].apply(safe_min)
        age_max = grouped['age_of_vehicle'].apply(safe_max)
        
        result_dict['age_of_vehicle_mean'] = age_mean.reindex(base_index, fill_value=-1)
        result_dict['age_of_vehicle_min'] = age_min.reindex(base_index, fill_value=-1)
        result_dict['age_of_vehicle_max'] = age_max.reindex(base_index, fill_value=-1)
    
    if 'engine_capacity_cc' in df_vehicle.columns:
        def safe_mean(x):
            valid = x.dropna()
            return valid.mean() if len(valid) > 0 else -1
        def safe_max(x):
            valid = x.dropna()
            return valid.max() if len(valid) > 0 else -1
        
        engine_mean = grouped['engine_capacity_cc'].apply(safe_mean)
        engine_max = grouped['engine_capacity_cc'].apply(safe_max)
        
        result_dict['engine_capacity_cc_mean'] = engine_mean.reindex(base_index, fill_value=-1)
        result_dict['engine_capacity_cc_max'] = engine_max.reindex(base_index, fill_value=-1)
    
    # Propulsion counts 
    if 'propulsion_code' in df_vehicle.columns:
        print("  - Aggregating propulsion_code counts...")
        propulsion_counts = df_vehicle.groupby(['collision_index', 'propulsion_code']).size().unstack(fill_value=0)
        propulsion_counts = propulsion_counts.reindex(base_index, fill_value=0)
        
        # Petrol (1), Diesel (2), Electric (3)
        if 1 in propulsion_counts.columns:
            result_dict['propulsion_petrol_count'] = propulsion_counts[1]
        else:
            result_dict['propulsion_petrol_count'] = pd.Series(0, index=base_index)
        if 2 in propulsion_counts.columns:
            result_dict['propulsion_diesel_count'] = propulsion_counts[2]
        else:
            result_dict['propulsion_diesel_count'] = pd.Series(0, index=base_index)
        if 3 in propulsion_counts.columns:
            result_dict['propulsion_electric_count'] = propulsion_counts[3]
        else:
            result_dict['propulsion_electric_count'] = pd.Series(0, index=base_index)
        
        # Hybrid (4 or 5)
        hybrid_cols = [c for c in [4, 5] if c in propulsion_counts.columns]
        if hybrid_cols:
            result_dict['propulsion_hybrid_count'] = propulsion_counts[hybrid_cols].sum(axis=1)
        else:
            result_dict['propulsion_hybrid_count'] = pd.Series(0, index=base_index)
        
        # Other (6-9)
        other_cols = [c for c in range(6, 10) if c in propulsion_counts.columns]
        if other_cols:
            result_dict['propulsion_other_count'] = propulsion_counts[other_cols].sum(axis=1)
        else:
            result_dict['propulsion_other_count'] = pd.Series(0, index=base_index)
    
    # Distance banding 
    if 'driver_distance_banding' in df_vehicle.columns:
        print("  - Aggregating driver_distance_banding counts...")
        distance_counts = df_vehicle.groupby(['collision_index', 'driver_distance_banding']).size().unstack(fill_value=0)
        distance_counts = distance_counts.reindex(base_index, fill_value=0)
        
        distance_mapping = {
            1: 'driver_distance_within5km_count',
            2: 'driver_distance_5to10km_count',
            3: 'driver_distance_10to50km_count',
            4: 'driver_distance_over50km_count'
        }
        
        for code, name in distance_mapping.items():
            if code in distance_counts.columns:
                result_dict[name] = distance_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        
        result_dict['driver_distance_unknown_count'] = pd.Series(0, index=base_index)
    
    # Mode for categorical codes 
    if 'vehicle_manoeuvre' in df_vehicle.columns and 'vehicle_manoeuvre_most_common' not in result_dict:
        mode_series = grouped['vehicle_manoeuvre'].apply(safe_mode)
        result_dict['vehicle_manoeuvre_most_common'] = mode_series.reindex(base_index).fillna(-1)
    if 'vehicle_direction_from' in df_vehicle.columns:
        mode_series = grouped['vehicle_direction_from'].apply(safe_mode)
        result_dict['vehicle_direction_from_mode'] = mode_series.reindex(base_index).fillna(-1)
    if 'vehicle_direction_to' in df_vehicle.columns:
        mode_series = grouped['vehicle_direction_to'].apply(safe_mode)
        result_dict['vehicle_direction_to_mode'] = mode_series.reindex(base_index).fillna(-1)
    if 'age_band_of_driver' in df_vehicle.columns:
        mode_series = grouped['age_band_of_driver'].apply(safe_mode)
        result_dict['age_band_of_driver_mode'] = mode_series.reindex(base_index).fillna(-1)
    if 'generic_make_model' in df_vehicle.columns:
        mode_series = grouped['generic_make_model'].apply(safe_mode)
        result_dict['generic_make_model_mode'] = mode_series.reindex(base_index).fillna(-1)
    if 'lsoa_of_driver' in df_vehicle.columns:
        mode_series = grouped['lsoa_of_driver'].apply(safe_mode)
        result_dict['lsoa_of_driver_mode'] = mode_series.reindex(base_index).fillna('unknown')
    
    # IMD decile 
    if 'driver_imd_decile' in df_vehicle.columns:
        def safe_mean(x):
            valid = x.dropna()
            return valid.mean() if len(valid) > 0 else -1
        
        imd_mean = grouped['driver_imd_decile'].apply(safe_mean)
        imd_mode = grouped['driver_imd_decile'].apply(safe_mode)
        
        result_dict['driver_imd_decile_mean'] = imd_mean.reindex(base_index, fill_value=-1)
        result_dict['driver_imd_decile_mode'] = imd_mode.reindex(base_index).fillna(-1)
    
    # Restricted lane count
    if 'vehicle_location_restricted_lane' in df_vehicle.columns:
        count_series = grouped['vehicle_location_restricted_lane'].apply(lambda x: (x != 0).sum())
        result_dict['vehicles_in_restricted_lane_count'] = count_series.reindex(base_index, fill_value=0)
    
    # Create aggregated DataFrame
    print(f"  - Created {len(result_dict)} aggregated features")
    vehicles_agg = pd.DataFrame(result_dict)
    
    # Here we need to ensure collision_index is in the index before resetting
    if vehicles_agg.index.name != 'collision_index':
        vehicles_agg.index.name = 'collision_index'
    
    vehicles_agg = vehicles_agg.reset_index()
    
    # Verify collision_index column exists - if reset_index created 'index' instead, rename it
    if 'collision_index' not in vehicles_agg.columns:
        if 'index' in vehicles_agg.columns:
            vehicles_agg = vehicles_agg.rename(columns={'index': 'collision_index'})
        else:
            # If neither exists then we know something is wrong so add collision_index from base_index
            vehicles_agg.insert(0, 'collision_index', base_index.values)
    
    # Final verification
    if 'collision_index' not in vehicles_agg.columns:
        raise ValueError("collision_index column is missing after aggregation!")
    
    print(f"  - Aggregated vehicle data shape: {vehicles_agg.shape}")
    print(f"  - Columns created: {len(vehicles_agg.columns) - 1} (excluding collision_index)")
    
    return vehicles_agg

# This function does almost the same as the previous one ( aggregate casualties data from teh casualties file )
def aggregate_casualty_data(df_casualty, df_collision, df_vehicle):
    print("\n" + "=" * 60)
    print("AGGREGATING CASUALTY DATA")
    print("=" * 60)
    
   
    print("\nStep 1: Removing duplicate columns from casualty file...")
    duplicate_cols = ['collision_year', 'collision_ref_no']
    cols_to_drop = [col for col in duplicate_cols if col in df_casualty.columns]
    if cols_to_drop:
        print(f"  - Dropping columns: {cols_to_drop}")
        df_casualty = df_casualty.drop(columns=cols_to_drop)
    
    print(f"  - Casualty data shape after dropping duplicates: {df_casualty.shape}")
    
    
    print("\nStep 2: Cleaning missing values...")
    df_casualty = clean_missing_values(df_casualty)
    
    
    print("\nStep 3: Grouping by collision_index...")
    grouped = df_casualty.groupby('collision_index')
    
    
    base_index = df_collision['collision_index'].unique()
    base_index = pd.Index(sorted(base_index), name='collision_index')
    
   
    print("\nStep 4: Building aggregated features...")
    result_dict = {}
    
    
    if 'casualty_reference' in df_casualty.columns:
        total_casualties = grouped['casualty_reference'].nunique()
        result_dict['total_casualties_from_casualty_file'] = total_casualties.reindex(base_index, fill_value=0)
    
    
    if 'casualty_severity' in df_casualty.columns:
        print("  - Aggregating casualty_severity counts...")
        severity_counts = df_casualty.groupby(['collision_index', 'casualty_severity']).size().unstack(fill_value=0)
        severity_counts = severity_counts.reindex(base_index, fill_value=0)
        
        severity_mapping = {
            1: 'casualty_severity_fatal_count',
            2: 'casualty_severity_serious_count',
            3: 'casualty_severity_slight_count'
        }
        
        for code, name in severity_mapping.items():
            if code in severity_counts.columns:
                result_dict[name] = severity_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
    
    
    if 'enhanced_casualty_severity' in df_casualty.columns:
        print("  - Aggregating enhanced_casualty_severity counts...")
        enhanced_severity_counts = df_casualty.groupby(['collision_index', 'enhanced_casualty_severity']).size().unstack(fill_value=0)
        enhanced_severity_counts = enhanced_severity_counts.reindex(base_index, fill_value=0)
        
        enhanced_mapping = {
            1: 'enhanced_casualty_severity_fatal_count',
            2: 'enhanced_casualty_severity_serious_count',
            3: 'enhanced_casualty_severity_slight_count'
        }
        
        for code, name in enhanced_mapping.items():
            if code in enhanced_severity_counts.columns:
                result_dict[name] = enhanced_severity_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
    
    
    if 'casualty_class' in df_casualty.columns:
        print("  - Aggregating casualty_class counts...")
        class_counts = df_casualty.groupby(['collision_index', 'casualty_class']).size().unstack(fill_value=0)
        class_counts = class_counts.reindex(base_index, fill_value=0)
        
        class_mapping = {
            1: 'casualty_class_driver_rider_count',
            2: 'casualty_class_passenger_count',
            3: 'casualty_class_pedestrian_count'
        }
        
        for code, name in class_mapping.items():
            if code in class_counts.columns:
                result_dict[name] = class_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
    
    
    if 'casualty_type' in df_casualty.columns:
        print("  - Aggregating casualty_type counts...")
        type_counts = df_casualty.groupby(['collision_index', 'casualty_type']).size().unstack(fill_value=0)
        type_counts = type_counts.reindex(base_index, fill_value=0)
        
        type_mapping = {
            0: 'casualty_type_pedestrian_count',
            1: 'casualty_type_cyclist_count',
            2: 'casualty_type_motorcycle_50cc_count',
            3: 'casualty_type_motorcycle_125cc_count',
            4: 'casualty_type_motorcycle_over125_count',
            5: 'casualty_type_motorcycle_over500cc_count',
            8: 'casualty_type_taxi_occupant_count',
            9: 'casualty_type_car_occupant_count',
            10: 'casualty_type_minibus_occupant_count',
            11: 'casualty_type_bus_occupant_count',
            16: 'casualty_type_horse_rider_count',
            17: 'casualty_type_agricultural_occupant_count',
            18: 'casualty_type_tram_occupant_count',
            19: 'casualty_type_van_occupant_count',
            20: 'casualty_type_goods_medium_occupant_count',
            21: 'casualty_type_goods_heavy_occupant_count',
            22: 'casualty_type_mobility_scooter_count',
            23: 'casualty_type_electric_motorcycle_count',
            90: 'casualty_type_other_count'
        }
        
        for code, name in type_mapping.items():
            if code in type_counts.columns:
                result_dict[name] = type_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        
        unknown_codes = list(range(97, 114))
        unknown_cols = [c for c in unknown_codes if c in type_counts.columns]
        if unknown_cols:
            result_dict['casualty_type_unknown_count'] = type_counts[unknown_cols].sum(axis=1)
        else:
            result_dict['casualty_type_unknown_count'] = pd.Series(0, index=base_index)
    
    
    if 'sex_of_casualty' in df_casualty.columns:
        print("  - Aggregating sex_of_casualty counts...")
        sex_counts = df_casualty.groupby(['collision_index', 'sex_of_casualty']).size().unstack(fill_value=0)
        sex_counts = sex_counts.reindex(base_index, fill_value=0)
        
        sex_mapping = {
            1: 'sex_of_casualty_male_count',
            2: 'sex_of_casualty_female_count',
            3: 'sex_of_casualty_unknown_count'
        }
        
        for code, name in sex_mapping.items():
            if code in sex_counts.columns:
                result_dict[name] = sex_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
    
    
    print("  - Aggregating numerical statistics...")
    if 'age_of_casualty' in df_casualty.columns:
        
        def safe_mean(x):
            valid = x.dropna()
            return valid.mean() if len(valid) > 0 else -1
        def safe_min(x):
            valid = x.dropna()
            return valid.min() if len(valid) > 0 else -1
        def safe_max(x):
            valid = x.dropna()
            return valid.max() if len(valid) > 0 else -1
        def safe_std(x):
            valid = x.dropna()
            return valid.std() if len(valid) > 0 else -1
        
        age_mean = grouped['age_of_casualty'].apply(safe_mean)
        age_min = grouped['age_of_casualty'].apply(safe_min)
        age_max = grouped['age_of_casualty'].apply(safe_max)
        age_std = grouped['age_of_casualty'].apply(safe_std)
        
        result_dict['age_of_casualty_mean'] = age_mean.reindex(base_index, fill_value=-1)
        result_dict['age_of_casualty_min'] = age_min.reindex(base_index, fill_value=-1)
        result_dict['age_of_casualty_max'] = age_max.reindex(base_index, fill_value=-1)
        result_dict['age_of_casualty_std'] = age_std.reindex(base_index, fill_value=-1)
    
    
    if 'pedestrian_location' in df_casualty.columns:
        count_series = grouped['pedestrian_location'].apply(lambda x: (x != 0).sum())
        result_dict['total_pedestrian_casualties_from_location'] = count_series.reindex(base_index, fill_value=0)
    if 'pedestrian_movement' in df_casualty.columns:
        count_series = grouped['pedestrian_movement'].apply(lambda x: (x != 0).sum())
        result_dict['total_pedestrian_casualties_from_movement'] = count_series.reindex(base_index, fill_value=0)
    if 'pedestrian_road_maintenance_worker' in df_casualty.columns:
        flag_series = grouped['pedestrian_road_maintenance_worker'].apply(lambda x: int((x == 1).any()))
        result_dict['any_road_worker_casualty'] = flag_series.reindex(base_index, fill_value=0)
    
    
    if 'car_passenger' in df_casualty.columns:
        count_series = grouped['car_passenger'].apply(lambda x: (x != 0).sum())
        result_dict['total_car_passengers'] = count_series.reindex(base_index, fill_value=0)
    if 'bus_or_coach_passenger' in df_casualty.columns:
        count_series = grouped['bus_or_coach_passenger'].apply(lambda x: (x != 0).sum())
        result_dict['total_bus_coach_passengers'] = count_series.reindex(base_index, fill_value=0)
    
    
    if 'casualty_imd_decile' in df_casualty.columns:
        def safe_mean(x):
            valid = x.dropna()
            return valid.mean() if len(valid) > 0 else -1
        
        imd_mean = grouped['casualty_imd_decile'].apply(safe_mean)
        imd_mode = grouped['casualty_imd_decile'].apply(safe_mode)
        
        result_dict['casualty_imd_decile_mean'] = imd_mean.reindex(base_index, fill_value=-1)
        result_dict['casualty_imd_decile_mode'] = imd_mode.reindex(base_index).fillna(-1)
    
    
    if 'age_band_of_casualty' in df_casualty.columns:
        mode_series = grouped['age_band_of_casualty'].apply(safe_mode)
        result_dict['age_band_of_casualty_mode'] = mode_series.reindex(base_index).fillna(-1)
    if 'lsoa_of_casualty' in df_casualty.columns:
        mode_series = grouped['lsoa_of_casualty'].apply(safe_mode)
        result_dict['lsoa_of_casualty_mode'] = mode_series.reindex(base_index).fillna('unknown')
    if 'casualty_injury_based' in df_casualty.columns:
        mode_series = grouped['casualty_injury_based'].apply(safe_mode)
        result_dict['casualty_injury_based_mode'] = mode_series.reindex(base_index).fillna(-1)
    
    
    if 'casualty_adjusted_serious' in df_casualty.columns:
        sum_series = grouped['casualty_adjusted_serious'].sum()
        result_dict['casualty_adjusted_serious_total'] = sum_series.reindex(base_index, fill_value=0)
    if 'casualty_adjusted_slight' in df_casualty.columns:
        sum_series = grouped['casualty_adjusted_slight'].sum()
        result_dict['casualty_adjusted_slight_total'] = sum_series.reindex(base_index, fill_value=0)
    
    
    if 'casualty_distance_banding' in df_casualty.columns:
        print("  - Aggregating casualty_distance_banding counts...")
        distance_counts = df_casualty.groupby(['collision_index', 'casualty_distance_banding']).size().unstack(fill_value=0)
        distance_counts = distance_counts.reindex(base_index, fill_value=0)
        
        distance_mapping = {
            1: 'casualty_distance_within5km_count',
            2: 'casualty_distance_5to10km_count',
            3: 'casualty_distance_10to50km_count',
            4: 'casualty_distance_over50km_count'
        }
        
        for code, name in distance_mapping.items():
            if code in distance_counts.columns:
                result_dict[name] = distance_counts[code]
            else:
                result_dict[name] = pd.Series(0, index=base_index)
        
        
        result_dict['casualty_distance_unknown_count'] = pd.Series(0, index=base_index)
    
    
    print(f"  - Created {len(result_dict)} aggregated features")
    casualties_agg = pd.DataFrame(result_dict)
    
    
    if casualties_agg.index.name != 'collision_index':
        casualties_agg.index.name = 'collision_index'
    
    casualties_agg = casualties_agg.reset_index()
    
    
    if 'collision_index' not in casualties_agg.columns:
        if 'index' in casualties_agg.columns:
            casualties_agg = casualties_agg.rename(columns={'index': 'collision_index'})
        else:
            
            casualties_agg.insert(0, 'collision_index', base_index.values)
    
    
    if 'collision_index' not in casualties_agg.columns:
        raise ValueError("collision_index column is missing after aggregation!")
    
    print(f"  - Aggregated casualty data shape: {casualties_agg.shape}")
    print(f"  - Columns created: {len(casualties_agg.columns) - 1} (excluding collision_index)")
    
    return casualties_agg

# This function just merges the data and displays some statistics about the process
def merge_accident_data():
    start_time = time.time()
    
    print("=" * 60)
    print("TASK 1: DATA MERGING WITH AGGREGATION")
    print("=" * 60)
    print(f"Started at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")
    
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "last 5 years dataset")
    output_dir = os.path.dirname(os.path.abspath(__file__))
    
    collision_file = os.path.join(data_dir, "dft-road-casualty-statistics-collision-last-5-years.csv")
    casualty_file = os.path.join(data_dir, "dft-road-casualty-statistics-casualty-last-5-years.csv")
    vehicle_file = os.path.join(data_dir, "dft-road-casualty-statistics-vehicle-last-5-years.csv")
    output_file = os.path.join(output_dir, "merged_accidents_data.csv")
    
    
    for file_path in [collision_file, casualty_file, vehicle_file]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
    
    print("\nStep 1: Loading datasets...")
    print(f"  - Loading collision data from: {collision_file}")
    df_collision = pd.read_csv(collision_file, low_memory=False)
    print(f"    Collision data shape: {df_collision.shape}")
    print(f"    Collision columns: {len(df_collision.columns)}")
    
    print(f"  - Loading casualty data from: {casualty_file}")
    df_casualty = pd.read_csv(casualty_file, low_memory=False)
    print(f"    Casualty data shape: {df_casualty.shape}")
    
    print(f"  - Loading vehicle data from: {vehicle_file}")
    df_vehicle = pd.read_csv(vehicle_file, low_memory=False)
    print(f"    Vehicle data shape: {df_vehicle.shape}")
    
    
    for name, df in [('Collision', df_collision), ('Casualty', df_casualty), ('Vehicle', df_vehicle)]:
        if 'collision_index' not in df.columns:
            raise ValueError(f"collision_index not found in {name} file!")
    
    
    target_col = None
    if 'enhanced_severity_collision' in df_collision.columns:
        target_col = 'enhanced_severity_collision'
    elif 'enhanced_collision_severity' in df_collision.columns:
        target_col = 'enhanced_collision_severity'
    
    if target_col:
        print(f"\n  - Target variable found: {target_col}")
    else:
        print("\n  WARNING: Target variable not found! Looking for 'enhanced_severity_collision'")
        print(f"  Available columns in collision file: {list(df_collision.columns)[:10]}...")
    
    
    print("\nStep 2: Keeping all collision attributes as-is...")
    print(f"  - Preserving all {len(df_collision.columns)} collision attributes")
    collisions = df_collision.copy()
    
    
    vehicle_start = time.time()
    vehicles_agg = aggregate_vehicle_data(df_vehicle, df_collision)
    vehicle_time = time.time() - vehicle_start
    print(f"\n  Vehicle aggregation completed in {vehicle_time:.2f} seconds ({vehicle_time/60:.2f} minutes)")
    
    
    casualty_start = time.time()
    casualties_agg = aggregate_casualty_data(df_casualty, df_collision, df_vehicle)
    casualty_time = time.time() - casualty_start
    print(f"\n  Casualty aggregation completed in {casualty_time:.2f} seconds ({casualty_time/60:.2f} minutes)")
    
    
    print("\n" + "=" * 60)
    print("MERGING ALL DATAFRAMES")
    print("=" * 60)
    
    print("\nStep 5: Merging collision with aggregated vehicles...")
    merged = collisions.merge(vehicles_agg, on='collision_index', how='left')
    print(f"  - After merging with vehicles: {merged.shape}")
    
    print("\nStep 6: Merging with aggregated casualties...")
    merged = merged.merge(casualties_agg, on='collision_index', how='left')
    print(f"  - Final merged shape: {merged.shape}")
    
    
    if 'collision_index' not in merged.columns:
        raise ValueError("collision_index column is missing after merge!")
    
    
    print("\nStep 7: Merged dataset statistics...")
    print(f"  - Total records: {len(merged):,}")
    print(f"  - Total columns: {len(merged.columns)}")
    print(f"  - Unique collision_index values: {merged['collision_index'].nunique():,}")
    print(f"  - Memory usage: {merged.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    
    duplicate_rows = merged.duplicated().sum()
    if duplicate_rows > 0:
        print(f"  WARNING: {duplicate_rows} duplicate rows found!")
    else:
        print(f"  - No duplicate rows ✓")
    
    
    print(f"\nStep 8: Saving merged dataset...")
    print(f"  - Saving to: {output_file}")
    merged.to_csv(output_file, index=False)
    print(f"  - File saved successfully!")
    
    
    print("\nStep 9: Preview of merged data...")
    print(f"\nFirst 10 columns: {list(merged.columns[:10])}")
    print(f"\nLast 10 columns: {list(merged.columns[-10:])}")
    print(f"\nFirst 3 rows (first 5 columns):")
    print(merged.iloc[:3, :5].to_string())
    
    
    total_time = time.time() - start_time
    end_time = time.time()
    
    print("\n" + "=" * 60)
    print("DATA MERGING COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\nTIMING SUMMARY:")
    print(f"  - Vehicle aggregation: {vehicle_time:.2f} seconds ({vehicle_time/60:.2f} minutes)")
    print(f"  - Casualty aggregation: {casualty_time:.2f} seconds ({casualty_time/60:.2f} minutes)")
    print(f"  - Total time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"  - Ended at: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print("=" * 60)
    
    return merged


if __name__ == "__main__":
    try:
        merged_data = merge_accident_data()
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

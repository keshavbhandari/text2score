import os
import urllib.request
import pandas as pd
import numpy as np
import sqlite3
import json
import argparse

def download_wjazzd_db(args):
    # Create artifacts directory if it doesn't exist
    os.makedirs('artifacts', exist_ok=True)

    # Download database file
    database_file_url = 'https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db'

    if not os.path.exists(args.database_file_path):
        print(f"Downloading database from {database_file_url}...")
        urllib.request.urlretrieve(database_file_url, args.database_file_path)
        print("Download complete!")
    else:
        print("Database file already exists.")



def fetch_sample(cursor, melid):
    # Query melody table for the given melid
    cursor.execute("SELECT * FROM melody WHERE melid = ?", (melid,))
    melody_rows = cursor.fetchall()
    
    if len(melody_rows) == 0:
        raise ValueError(f"No melody found with melid {melid}")
        
    # Get column names
    cursor.execute("PRAGMA table_info(melody)")
    columns = cursor.fetchall()
    column_names = [col[1] for col in columns]
    
    # Create list containing all rows
    melody_list = []
    for row in melody_rows:
        row_dict = {}
        for col in column_names:
            row_dict[col] = row[column_names.index(col)]
        melody_list.append(row_dict)
    
    return melody_list

def fetch_sections(cursor, melid):
    cursor.execute("SELECT * FROM sections WHERE melid = ?", (melid,))
    sections_rows = cursor.fetchall()

    # Get column names
    cursor.execute("PRAGMA table_info(sections)")
    columns = cursor.fetchall()
    column_names = [col[1] for col in columns]

    sections_list = []
    for row in sections_rows:
        row_dict = {}
        for col in column_names:
            row_dict[col] = row[column_names.index(col)]
        sections_list.append(row_dict)

    return sections_list

def fetch_solo_info(cursor, melid):
    cursor.execute("SELECT * FROM solo_info WHERE melid = ?", (melid,))
    solo_info_rows = cursor.fetchall()

    # Get column names
    cursor.execute("PRAGMA table_info(solo_info)")
    columns = cursor.fetchall()
    column_names = [col[1] for col in columns]

    solo_info_list = []
    for row in solo_info_rows:
        row_dict = {}
        for col in column_names:
            row_dict[col] = row[column_names.index(col)]
        solo_info_list.append(row_dict)

    return solo_info_list
    

def compute_beat_fraction(tatum, tatumprops, beat):
    assert len(tatum) == len(tatumprops)
    assert len(tatum) == len(beat)
    result = []
    for i in range(len(tatum)):
        props = list(eval(tatumprops[i]))
        sum_ = sum(props)
        normalized_props = [x / sum_ for x in props]
        cumsum = np.cumsum([0] + normalized_props[:-1])
        result.append(float(cumsum[tatum[i] - 1] + beat[i]))
    return result

def compute_beat_in_song(beatfraction, bar, num, denom):
    result = []
    for i in range(len(beatfraction)):
        if num[i] == 4 and denom[i] == 4:
            beats_per_bar = 4
        elif num[i] == 3 and denom[i] == 4:
            beats_per_bar = 3
        elif num[i] == 2 and denom[i] == 4:
            beats_per_bar = 2
        elif num[i] == 6 and denom[i] == 8:
            beats_per_bar = 3
        elif num[i] == 5 and denom[i] == 4:
            beats_per_bar = 5
        elif num[i] == 6 and denom[i] == 4:
            beats_per_bar = 6
        else:
            raise ValueError(f"Invalid time signature: {num[i]}/{denom[i]}")
        result.append(float(bar[i] * beats_per_bar + beatfraction[i]))
    return result

def compute_normalized_duration(duration, beatdur):
    return [float(duration[i] / beatdur[i]) for i in range(len(duration))]

def compute_timesignature(num, denom):
    return [str(num[i]) + '/' + str(denom[i]) for i in range(len(num))]

def get_nextisrest(onset, duration):
    eps = 0.2 # maybe should be tempo-related
    result = []
    for i in range(len(onset) -1):
        if np.abs(duration[i] + onset[i] - onset[i+1]) < eps:
            result.append(False)
        else:
            result.append(True)
    return result

def expand_numeric_section_notation(num_notes, section_data):
    start_indexes = section_data['start'].values.astype(int)
    end_indexes = section_data['end'].values.astype(int)
    values = section_data['value'].values.astype(int)
    result = np.zeros(num_notes, dtype=int)
    for i in range(len(start_indexes)):
        result[start_indexes[i]:end_indexes[i] + 1] = values[i]
    return result.tolist()

def expand_str_section_notation(num_notes, section_data):
    start_indexes = section_data['start'].values.astype(int)
    end_indexes = section_data['end'].values.astype(int)
    values = section_data['value'].values
    result = ['' for _ in range(num_notes)]
    indexes = [0 for _ in range(num_notes)]
    counter = 0
    for i in range(len(start_indexes)):
        for j in range(start_indexes[i], end_indexes[i] + 1):
            result[j] = values[i]
            indexes[j] = counter
        counter += 1
    return result, indexes

     
def prepare_sample(cursor, melid):
    # Check if melid is within valid range
    if not isinstance(melid, int) or melid < 1 or melid > 456:
        raise ValueError("melid must be an integer between 1 and 456")

    melody_list = fetch_sample(cursor, melid)
    melody_df = pd.DataFrame(melody_list)

    subtatum = melody_df['subtatum'].values
    assert np.all(subtatum == 0)

    sections_list = fetch_sections(cursor, melid)
    sections_df = pd.DataFrame(sections_list)
    chord_data = sections_df[sections_df['type'] == 'CHORD']
    phrase_data = sections_df[sections_df['type'] == 'PHRASE']
    form_data = sections_df[sections_df['type'] == 'FORM']
    idea_data = sections_df[sections_df['type'] == 'IDEA']
    chorus_data = sections_df[sections_df['type'] == 'CHORUS']

    
    midipitch = melody_df.pitch.values.astype(int).tolist()
    beatfraction = compute_beat_fraction(melody_df['tatum'].values, melody_df['tatumprops'].values, melody_df['beat'].values)
    beatinsong = compute_beat_in_song(beatfraction, melody_df['bar'].values, melody_df['num'].values, melody_df['denom'].values)
    duration = compute_normalized_duration(melody_df['duration'].values, melody_df['beatdur'].values)
    timesignature = compute_timesignature(melody_df['num'].values, melody_df['denom'].values)
    nextisrest = get_nextisrest(melody_df['onset'].values, melody_df['duration'].values)
    num_notes = len(melody_df)
    chorus = expand_numeric_section_notation(num_notes, chorus_data)
    chord, _ = expand_str_section_notation(num_notes, chord_data)
    phrase_ix = expand_numeric_section_notation(num_notes, phrase_data)
    idea_value, idea_ix = expand_str_section_notation(num_notes, idea_data)
    form, _ = expand_str_section_notation(num_notes, form_data)

    solo_info = fetch_solo_info(cursor, melid)
    solo_info_df = pd.DataFrame(solo_info)

    return {
        'id': f'WJD{str(melid).zfill(3)}',
        'performer': solo_info_df['performer'].values[0],
        'title': solo_info_df['title'].values[0],
        'instrument': solo_info_df['instrument'].values[0],
        'key': solo_info_df['key'].values[0],
        'style': solo_info_df['style'].values[0],
        'avgtempo': float(solo_info_df['avgtempo'].values[0]),
        'tempoclass': solo_info_df['tempoclass'].values[0],
        'rhythmfeel': solo_info_df['rhythmfeel'].values[0],

        'features': {
            'midipitch': midipitch,
            'beat': beatfraction,
            'beatinsong': beatinsong,
            'duration': duration,
            'timesignature': timesignature,
            'nextisrest': nextisrest,
            'chorus': chorus,
            'form': form,
            'chord': chord,
            'phrase_ix': phrase_ix,
            'idea_value': idea_value,
            'idea_ix': idea_ix,
        }
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--database_file_path', type=str, default='artifacts/wjazzd.db')
    parser.add_argument('--output_file_path', type=str, default='data/wjd_data.jsonl')
    args = parser.parse_args()

    # download_wjazzd_db()
    download_wjazzd_db(args)

    conn = sqlite3.connect(args.database_file_path)
    cursor = conn.cursor()

    with open(args.output_file_path, 'w') as f:
        for i in range(1, 457):
            try:
                data = prepare_sample(cursor, i)
                f.write(json.dumps(data) + '\n')
            except Exception as e:
                print(f"Error processing melody {i}: {e}")
                continue
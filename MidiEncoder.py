import py_midicsv as pm
import glob, os, csv
import random
import argparse


class MidiEncoder:
    def __init__(self):
        self.global_tempo = 500000 # 0.5 seconds per beat / 120 beats per minute
        self.pedal_encoding = '_'
        self.te_cap = 5 # Tick Encoding Character Count Ceiling
        self.bin_zero = '~'
        self.bin_one = '|'
        self.time_encodings = [self.bin_zero, self.bin_one]
        self.segments = [
            {"prefix": "~~", "min": 0, "max": 63, "bit_length": 6},
            {"prefix": "~|", "min": 64, "max": 511, "bit_length": 9},
            {"prefix": "|~", "min": 512, "max": 4095, "bit_length": 12},
            {"prefix": "||", "min": 4096, "max": 8000, "bit_length": 13},
        ]

        self.note_encodings = [
            '#', '$', '%', # A, Bb, B
            '&', "'", '(', ')', '*', '+', ',', '-', ':' , ';', '<', '=', # C, Db, D, Eb, E, F, F#, G, Ab, A, Bb, B
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I' , 'J', 'K', 'L', # C ...
            'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U' , 'V', 'W', 'X',
            'Y', 'Z', '0', '1', '2', '3', '4', '5', '6' , '7', '8', '9',
            'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i' , 'j', 'k', 'l',
            'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u' , 'v', 'w', 'x',
            'y', 'z', '.', '/', '>', '?', '@', '[', '\\', ']', '^', '!',
            '`' # C
        ] # UNUSED CHARACTERS: ' ', '"', '{', '}'

    def compile_dataset(self, input_dir, output_dir, dataset_name, max_songs=200):
        '''Generates a dataset folder of a txt, mid, and csv file'''
        dataset_dir = os.path.join(output_dir, f'{dataset_name}')
        if not os.path.exists(dataset_dir):
            os.makedirs(dataset_dir)
        text_filepath = os.path.join(dataset_dir, f'{dataset_name}.txt')
        midi_filepath = os.path.join(dataset_dir, f'{dataset_name}.mid')
        text = self.compile_midi_dir(input_dir, text_filepath, max_songs=max_songs)
        self.sample_to_midi(text, midi_filepath, delete_csv=False)

    def compile_midi_dir(self, input_dir, output_filepath, max_songs=300):
        '''Encodes a directory of MIDI files into a text-encoded dataset'''
        midi_files = glob.glob(os.path.join(input_dir, '**', '*.mid'), recursive=True)
        song_csvs = [pm.midi_to_csv(file) for file in midi_files]
        
        # Cap the number of songs
        song_csvs = random.sample(song_csvs, min(len(song_csvs), max_songs))

        # Isolate note, pedal, and tempo rows
        filtered_song_csvs = []
        keep_rows = ["Header", "Note", "Control", "Tempo"]
        for song_csv in song_csvs:
            rows = [row.strip('\n').split(',') for row in song_csv]
            filtered_song_csvs.append([row for row in rows if len(row) > 2 and any(keyword in row[2] for keyword in keep_rows)])

        # Collapse any separate tracks
        song_csvs = [sorted([row for row in song_csv if int(row[1]) >= 0], key=lambda row: int(row[1])) for song_csv in filtered_song_csvs]
        
        # Scale timesteps considering ticks-per-beat and tempo mappings
        song_csvs = [self.globalize_timesteps(song_csv) for song_csv in song_csvs]

        # Shuffle Songs
        random.shuffle(song_csvs)

        # Compile encoded text dataset
        text_encoding = ''
        for song_csv in song_csvs:
            for row in song_csv:
                time_interval, message, pitch, velocity = int(row[1]), row[2], int(row[-2]), int(row[-1])
                text_encoding += self.encode_tick_value(time_interval)
                if 20 <= pitch < 108:
                    if 'Control' in message:
                        if len(text_encoding) > 0 and text_encoding[-1] != self.pedal_encoding:
                            if velocity == 0:
                                text_encoding += self.pedal_encoding 
                            else:
                                text_encoding += self.pedal_encoding * 2
                    elif 'Note' in message:
                        text_encoding += self.note_encodings[pitch - 20]

        # Save and return text encoding
        with open(output_filepath, 'w') as file:
            file.write(text_encoding)
            file.close()
        return text_encoding
    
    def csv_to_midi(self, csv_filepath, delete_csv=True):
        '''Converts a CSV file to MIDI'''
        midi_object = pm.csv_to_midi(csv_filepath)
        midi_filepath = f'{csv_filepath[:-3]}mid'
        with open(midi_filepath, "wb") as output_file:
            midi_writer = pm.FileWriter(output_file)
            midi_writer.write(midi_object)
        if delete_csv:
            os.remove(csv_filepath)

    def decode_tick_value(self, s):
        '''Convert from tick encoding to a number'''
        # Extract the segment prefix and binary portion
        # prefix = s[:2]
        # binary_rep = s[2:]
        
        # # Identify the segment based on the prefix
        # for segment in self.segments:
        #     if segment["prefix"] == prefix:
        #         # Map 'A' to '0' and 'B' to '1' for binary reconstruction
        #         binary_value = ''.join(['0' if char == self.bin_zero else '1' for char in binary_rep])
        #         # Convert binary string to integer and add the segment's minimum to adjust range
        #         tick_value = int(binary_value, 2) + segment["min"]
        #         return tick_value

        # raise ValueError("Invalid encoded value")

        return len(s) * 30

    def encode_tick_value(self, n):
        '''Convert from a number to tick encoding'''
        # # Cap tick values at 8000
        # if n > 8000: n = 8000
        # # Identify the segment for the tick value
        # for segment in self.segments:
        #     if segment["min"] <= n <= segment["max"]:
        #         # Convert tick value to binary with padding to match segment's bit length
        #         binary_rep = bin(n - segment["min"])[2:].zfill(segment["bit_length"])
        #         # Map binary '0' to 'A' and '1' to 'B'
        #         encoded_value = ''.join([self.bin_zero if bit == '0' else self.bin_one for bit in binary_rep])
        #         # Return with prefix
        #         return segment["prefix"] + encoded_value

        # raise ValueError("Tick value out of range")
        # Cap tick values at 8000
        
        if n > 3000: n = 3000
        return int(n / 30) * ' '
    
    def find_nearest_tempo(self, row_index, csv, default=500000):
        '''Find the most recent tempo of a row'''
        if row_index >= 0:
            while row_index >= 0:
                row = csv[row_index]
                if 'Tempo' in row[2]:
                    return int(row[-1])
                row_index -= 1
        return default
    
    def generate_transpositions(self, csv, degree_up, degree_down):
        '''Returns specified transpositions'''
        transpositions = []

        # Generate degree_up transpositions
        for degree in range(1, degree_up + 1):
            transposed_csv_up = [self.transpose_row(row.copy(), degree) for row in csv]
            transpositions.append(transposed_csv_up)

        # Generate degree_down transpositions
        for degree in range(1, degree_down + 1):
            transposed_csv_down = [self.transpose_row(row.copy(), -degree) for row in csv]
            transpositions.append(transposed_csv_down)

        return transpositions

    def globalize_timesteps(self, csv):
        '''Embeds tempo mappings into ticks-per-beat values'''
        try: # Detecting ticks-per-beat
            ticks_per_beat = int(csv[0][-1])
        except (ValueError, IndexError) as e:
            print(f'Error Reading Header Row: {e}\nSetting Ticks-Per-Beat to 480')
            ticks_per_beat = 480

        # Filter out all but note, pedal, and tempo rows
        csv = [row for row in csv if any(keyword in row[2] for keyword in ["Note", "Control", "Tempo"])]

        # Iterate over csv
        norm_csv = []
        previous_ticks = 0
        
        for i in range(len(csv)):
            row = csv[i]

            # Skip tempo rows because they don't get encoded
            if 'Tempo' in row[2]:
                continue

            # Core logic for normalizing time values
            current_tempo = self.find_nearest_tempo(i, csv, default=self.global_tempo)
            current_ticks = int(row[1])
            delta_ticks = (current_ticks - previous_ticks) * (480 / ticks_per_beat)
            delta_seconds = delta_ticks * (current_tempo / (480 * 1000000))
            norm_ticks = int(delta_seconds * ((480 * 1000000) / self.global_tempo))

            # Constructing normalized csv
            if any(keyword in row[2] for keyword in ["Note", "Control"]):
                norm_row = [row[0], norm_ticks, row[2], row[3], row[4], row[5]]
                norm_csv.append(norm_row)

            previous_ticks = current_ticks

        return norm_csv

    def parse_sample(self, sample):
        '''Converts an encoded text sample to a list of csv rows'''
        csv = [['0', '0', 'Header', '1', '7', '480'], ['1', '0', 'Start_track'], ['1', '0', 'Tempo', '500000']]
        note_state = {char: False for char in self.note_encodings}  # False = off, True = on
        current_time = '0'

        # Iterate through sample
        i = 0
        while i < len(sample):
            char = sample[i]

            # Set current time when loop breaks out of the time encoding
            # if current_time != '0' and char not in self.time_encodings:
            if current_time != '0' and char != ' ':
                current_time = str(self.decode_tick_value(current_time))

            # Handle time
            # if char in self.time_encodings:
            if char == ' ':
                if current_time == '0':
                    current_time = char
                else:
                    current_time += char
                i += 1
                continue

            # Handle notes
            elif char in self.note_encodings:
                note_idx = self.note_encodings.index(char)
                pitch = str(20 + note_idx)
                if note_state[char] == False: # This is a Note_on event
                    csv.append(['1', current_time, 'Note_on_c', '0', pitch, '100'])
                    note_state[char] = True  # Mark the note as on
                else: # This is a Note_off event
                    csv.append(['1', current_time, 'Note_off_c', '0', pitch, '0'])
                    note_state[char] = False  # Mark the note as off

            # Handle pedal
            elif char == self.pedal_encoding:
                if len(sample) > i + 3:
                    next_char = sample[i + 1]
                    if next_char == self.pedal_encoding: # This is a "Pedal on" event
                        csv.append(['1', current_time, 'Control_c', '0', '64', '127'])
                        i += 1
                    else: # This is a "Pedal off" event
                        csv.append(['1', current_time, 'Control_c', '0', '64', '0'])

            # Skip everything else
            current_time = '0'
            i += 1

        # Append tailing template rows
        csv.append(['1', '0', 'End_track'])
        csv.append(['0', '0', 'End_of_file'])

        # Reformat time
        csv = self.reformat_interval_time(csv)

        return csv

    def reformat_interval_time(self, csv):
        '''Refomats interval time to delta'''
        for i in range(1, len(csv)):
            previous_timestep = int(csv[i - 1][1])
            current_timestep = int(csv[i][1])
            csv[i][1] = str(current_timestep + previous_timestep)
        return csv

    def sample_to_midi(self, sample, output_filepath, delete_csv=True):
        '''Converts a sample to MIDI'''
        csv_filepath = f'{output_filepath[:-3]}csv'
        self.sample_to_csv(sample, csv_filepath)
        self.csv_to_midi(csv_filepath, delete_csv=delete_csv)

    def sample_to_csv(self, sample, output_filepath):
        '''Converts and saves a sample to CSV'''
        csv = self.parse_sample(sample)
        self.save_csv(csv, output_filepath)

    def save_csv(self, csv_object, save_filepath):
        '''Saves a single csv to a given filepath'''
        with open(save_filepath, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerows(csv_object)

    def save_csv_group(self, csv_list, save_dir):
        '''Saves a list of csvs to a given directory'''
        for idx, csv in enumerate(csv_list, start=1):
            self.save_csv(csv, os.path.join(save_dir, f'song_csv{idx}.csv'))

    def save_text(self, text, filepath):
        '''Save a string to a txt file'''
        with open(filepath, 'w') as file:
            file.write(text)
            file.close()

    def transpose_row(self, row, shift):
        """Transposes the pitch (second from last column) in a single row by the given shift."""
        if 'Note' in row[2]:
            new_pitch = int(row[4]) + shift
    
            # Handle pitch exceeding 127
            if new_pitch > 127:
                new_pitch -= 11
    
            # Handle pitch dropping below 0
            elif new_pitch < 0:
                new_pitch += 11
    
            # Update the row with the new pitch value
            row[4] = str(new_pitch)
            
        return row


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode a directory of MIDI files to text and back to a demo MIDI.")
    parser.add_argument("--input-dir", required=True, help="Directory containing .mid files (searched recursively).")
    parser.add_argument("--output-dir", default="Encoding", help="Directory to write outputs (txt and mid).")
    parser.add_argument("--name", default="dataset", help="Base name for output files (without extension).")
    parser.add_argument("--max-songs", type=int, default=200, help="Maximum number of MIDI files to include.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    encoder = MidiEncoder()
    os.makedirs(args.output_dir, exist_ok=True)
    text_path = os.path.join(args.output_dir, f"{args.name}.txt")
    mid_path = os.path.join(args.output_dir, f"{args.name}.mid")
    text = encoder.compile_midi_dir(args.input_dir, text_path, max_songs=args.max_songs)
    encoder.sample_to_midi(text, mid_path, delete_csv=False)
    print(f"Wrote: {text_path}")
    print(f"Wrote: {mid_path}")
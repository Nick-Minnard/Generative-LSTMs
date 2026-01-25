from MidiEncoder import *
import numpy as np
import time
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Activation, Dropout
from keras.optimizers import RMSprop
from keras.callbacks import ModelCheckpoint
from keras.utils import to_categorical


class Model:
    def __init__(self, dataset_path, max_gb=10):
        '''Init default and placeholder hyperparams and load the given dataset'''
        self.dataset_path = dataset_path # Path to dataset compiled with MidiEncoder
        self.seq_length = 100 # n characters per input sequence
        self.step = 2 # Step size for creating sequences along a dataset
        self.learning_rate = 0.001 # A conventional learning rate
        self.lstm_neurons = 1024 # The size of LSTM layers
        self.dropout_rate = 0.1 # Percentage of neurons dropped
        self.activation_function = 'softmax' # Typical for classification tasks
        self.loss_function = 'categorical_crossentropy' # Also typical for classification

        self.text = None # The dataset in string format
        self.vocab = None # A set of all unique characters
        self.char_to_idx = None # Vocab to index mapping
        self.idx_to_char = None # Index to vocab mapping
        self.encoded_text = None # Integer-encoded characters
        self.n_chars = None # Character count
        self.n_vocab = None # Number of unique characters

        self.sequences = [] # Inputs
        self.next_chars = [] # Outputs

        self.x = None # Training inputs
        self.y = None # Training outputs

        self.model = None # The Tensoflow LSTM model

        self.midi_encoder = MidiEncoder() # MidiEncoder used to parse midi encodings

        self.load_dataset(max_gb=max_gb)

    def calc_partition_size(self):
        '''Return storage size in GB required to load the dataset'''

        # Calculate the number of elements in X and y
        n_elements_X = len(self.sequences) * self.seq_length * self.n_vocab
        n_elements_y = len(self.sequences) * self.n_vocab
        
        # Calculate storage in bytes (1 byte per boolean element)
        storage_X = n_elements_X * 1
        storage_y = n_elements_y * 1
        
        # Convert storage to gigabytes
        storage_X_gb = storage_X / (1024**3)
        storage_y_gb = storage_y / (1024**3)
        return storage_X_gb + storage_y_gb

    def compile(self):
        '''Compiles the LSTM model'''
        self.model = Sequential()

        # First LSTM layer
        self.model.add(LSTM(self.lstm_neurons, input_shape=(self.seq_length, self.n_vocab), return_sequences=True))
        self.model.add(Dropout(self.dropout_rate))

        # Second LSTM layer
        self.model.add(LSTM(self.lstm_neurons))
        self.model.add(Dropout(self.dropout_rate))

        # Fully connected layer
        self.model.add(Dense(self.n_vocab))
        self.model.add(Activation(self.activation_function)) 

        # RMSprop is a variant of stochastic gradient descent (SGD) that adapts the learning rate based on the average of recent gradients, making it well-suited for RNNs.
        self.model.compile(loss=self.loss_function, optimizer=RMSprop(learning_rate=self.learning_rate))

        # Display model architecture
        self.summary()

    def detect_available_gpus(self):
        '''Displays gpus available for use by Tensorflow'''
        print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
        print("Process device: ", tf.test.gpu_device_name())

    def find_largest_matching_slice(self, original, mimic, verbose=True):
        '''Finds the largest matching substring betewen the dataset and a piece of model output'''
        n = len(original)
        m = len(mimic)
        
        # Create a 2D array to store lengths of longest common suffixes
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        
        # Variables to store the maximum length and the index at which it ends
        max_len = 0
        end_index_orig = 0
        end_index_mimic = 0

        # Build the dp array
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if original[i - 1] == mimic[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                    if dp[i][j] > max_len:
                        max_len = dp[i][j]
                        end_index_orig = i
                        end_index_mimic = j
        
        # Get the largest matching substring
        if max_len > 0:
            start_index_orig = end_index_orig - max_len
            start_index_mimic = end_index_mimic - max_len
            matching_slice = original[start_index_orig:end_index_orig]

            if verbose:
                print(f"\n{'='*10}Largest Plagarized Slice{'='*10}")
                print(f"Original Size: {len(original)}")
                print(f"Sample Size: {len(mimic)}")
                print(f"Original Data Index: {start_index_orig}")
                print(f"Mimicked Data Index: {start_index_mimic}")
                print(f"Largest Matching Slice: ({max_len} characters long)\n{matching_slice}")
            
        else:
            if verbose:
                print("No matching slices found.")
    
    def generate_and_test_sample(self, n_chars, temp=1.0):
        '''Returns a random slice of training text'''
        seed_index = random.randrange(0, len(self.text) - self.seq_length - 1)
        seed = self.text[seed_index:seed_index + self.seq_length]
        original = self.text[seed_index:seed_index + self.seq_length + n_chars]
        sample = self.generate_sample(seed=seed, n_chars=n_chars, temp=temp, verbose=True)
        self.find_largest_matching_slice(original, sample[self.seq_length:])
        return sample

    def generate_sample(self, seed, n_chars, temp=1.0, verbose=True):
        '''Generate a sample with the model'''
        sample_window, sample = seed, seed

        if verbose:
            print(seed, end='', flush=True)

        # Loop once per character
        for i in range(n_chars):
            next_char = self.predict(sample_window, temp)

            # Shift the window forward
            sample += next_char
            if verbose:
                print(next_char, end='', flush=True)
            sample_window = sample_window[1:] + next_char

        return sample

    def load_dataset(self, max_gb=10):
        '''Preprocesses the dataset'''
        try:
            self.text = open(self.dataset_path, 'rb').read().decode(encoding='utf-8')
            self.vocab = sorted(list(set(self.text)))
            self.char_to_idx = {c: i for i, c in enumerate(self.vocab)}
            self.idx_to_char = {i: c for i, c in enumerate(self.vocab)}
    
            # Encode text to integer data
            self.encoded_text = np.array([self.char_to_idx[c] for c in self.text])
    
            # Partition Metrics
            self.n_chars = len(self.text)
            self.n_vocab = len(self.vocab)
    
            # Extract input sequences and outputs
            for i in range(0, self.n_chars - self.seq_length, self.step):
                
                # Extract sequence (X)
                self.sequences.append(self.encoded_text[i:i + self.seq_length])
                
                # Extract the character directly following the sequence (y)
                self.next_chars.append(self.encoded_text[i + self.seq_length])
    
            # Break from the function if the dataset is over the maximum gb value
            partition_size = self.calc_partition_size()
            if partition_size >= max_gb:
                print(f'Error: Dataset partition of size {partition_size} exceed max_gb of {max_gb}')
                return
            
            # Construct partition skeletons
            self.x = np.zeros((len(self.sequences), self.seq_length, self.n_vocab), dtype=bool)
            self.y = np.zeros((len(self.sequences), self.n_vocab), dtype=bool)
    
            # Populate with the dataset
            for i, sequence in enumerate(self.sequences):
                for t, char_idx in enumerate(sequence):
                    self.x[i, t, char_idx] = 1
                self.y[i, self.next_chars[i]] = 1

            # Log successfull loading of dataset
            print('Dataset successfully loaded')

        except Exception as e:
            print(f'Error loading dataset: {e}')

    def load_model(self, filepath):
        '''Loads a model from the same EXACT dataset'''
        self.model = keras.models.load_model(filepath)
        self.model.compile(loss=self.loss_function, optimizer=RMSprop(learning_rate=self.learning_rate))

    def summary(self):
        '''Returns model architecture'''
        self.model.summary()

    def parameter_summary(self):
        '''Returns testing parameters'''
        pass

    def pull_random_training_seed(self):
        '''Returns a random seed directly from the dataset'''
        seed_index = random.randrange(0, len(self.text) - self.seq_length - 1)
        return self.text[seed_index:seed_index + self.seq_length]

    def predict(self, seed, temp=1.0):
        '''Predicts the next character in the sequence'''
        x_pred = np.zeros((1, self.seq_length, self.n_vocab))
        for t, char in enumerate(seed):
            x_pred[0, t, self.char_to_idx[char]] = 1

        # Predict next in sequence
        preds = self.model.predict(x_pred, verbose=0)[0]
        next_index = self.sample_predictions(preds, temp)
        return self.idx_to_char[next_index]

    def sample_predictions(self, preds, temp=1.0):
        '''Sample model predictions at a given temperature'''
        preds = np.asarray(preds).astype('float64')
        preds = np.log(preds) / temp
        exp_preds = np.exp(preds)
        preds = exp_preds / np.sum(exp_preds)
        probas = np.random.multinomial(1, preds, 1)
        return np.argmax(probas)

    def save(self, filepath):
        '''Saves the model in h5 format'''
        self.model.save(filepath, save_format='h5')
        print(f"Model weights saved at {filepath}")

    def set_model_params(self, lstm_neurons=1024, dropout_rate=0.1):
        '''Update model params for dataset-specific needs'''
        self.lstm_neurons = lstm_neurons
        self.dropout_rate = dropout_rate

    def set_preprocessing_params(self, seq_length=100, step=1):
        '''Update preprocessing params for dataset-specific needs'''
        self.seq_length = seq_length
        self.step = step

    def test_checkpoint_batch(self, dirpath, n_chars, temp=1.0, is_midi=True, verbose=1):
        '''Tests all models in a given directory'''
        model_files = glob.glob(os.path.join(dirpath, '*.h5'))
        for idx, model_file in enumerate(model_files):

            # Naming conventions
            model_name = os.path.splitext(os.path.basename(model_file))[0]
            test_name = f'{model_name}_temp{str(temp).replace(".", "")}_n{n_chars}'
            model_dir = os.path.join(dirpath, model_name)
            if not os.path.exists(model_dir):
                os.makedirs(model_dir)

            # Load the model
            self.load_model(model_file)

            # Generate output
            seed = self.pull_random_training_seed()
            start_time = time.time()
            output = self.generate_sample(seed=seed, n_chars=n_chars, temp=temp, verbose=False if verbose < 2 else True)
            end_time = time.time()
            if verbose > 0:
                print(f'File {idx+1} / {len(model_files)}    Time (s): {round(end_time - start_time)}')

            # Save output to a txt file
            text_filepath = os.path.join(model_dir, f'{test_name}.txt')
            self.midi_encoder.save_text(output, text_filepath)

            # Convert midi text to CSV and MIDI files
            if is_midi:
                midi_filepath = os.path.join(model_dir, f'{test_name}.mid')
                self.midi_encoder.sample_to_midi(output, midi_filepath, delete_csv=False)

    def train(self, epochs, save_dirpath, save_step=100, batch_size=64, ckpt=1):
        '''Trains model on the preprocessed dataset'''

        # Iterate through epochs one at a time to enable incremental model saving
        for epoch in range(ckpt, epochs + ckpt):
            
            # Train the model for one epoch
            self.model.fit(self.x, self.y, batch_size=batch_size, epochs=1)
            
            # Save the model weights manually every increment
            if epoch % save_step == 0:
                self.save(os.path.join(save_dirpath, f'ckpt_{epoch}.h5'))

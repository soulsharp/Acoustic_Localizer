# Acoustic_Localizer 

A robot that can localize the azimuthal angle of a sound source. Uses three INMP441 MEMS Sensors to localize the source of sound, and has been tested with the snapping sound of fingers.These 3 microphones have been placed 120 degrees apart with an inter-pair separation of aroud 69mm. Uses GCC-PHAT based localization.

## Quickstart

1. Clone the repository:

```bash
git clone https://github.com/soulsharp/Acoustic_Localizer
```

2. Install dependencies using pip:

```bash
pip install -r requirements.txt
```

3. Run the localizer_snapshots file in calibration mode to record the total noise level in the room and snap 10 times 10-20 cm above the setup at an interval of about 2s:

```bash
python localizer_snapshots.py --calibrate
```

4. Paste the result onto the following line at the beginning of localizer_snapshots.py(A sample with random values has been pasted here, replace with your own recordijgs) : 
```bash
CAL_OFFSET_SAMPLES = np.array([-1.56, 0.88, 2.62])
```


5. Run in normal mode:

```bash
python localizer_snapshots.py
```

## Caveats and Considerations:

1. Given the servo motor arm's 180 degrees motion constraint, the device is only able to localize sounds that come from 180 degrees in front of the setup.

2. The code has not been optimized for latency yet. So the snapping of the motor horn to the source might not be instantaneous

3. The current version of the code responds to the loudest sound that it hears. Once the AI model trained on specific keywords is integrated here, it could localize specific sounds only.

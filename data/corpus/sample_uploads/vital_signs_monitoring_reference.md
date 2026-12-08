# Physiological Vital Signs and Non-Invasive Monitoring Reference

## 1. Pulse Oximetry and Peripheral Oxygen Saturation (SpO2)

Pulse oximetry estimates arterial hemoglobin oxygen saturation (SpO2) non-invasively using differential absorption of red light (660 nm) and near-infrared light (880–940 nm) across pulsatile capillary beds. According to WHO pulse oximetry training references, a normal resting SpO2 at sea level in healthy individuals typically ranges from 95% to 100%.

Readings of 94% or lower warrant careful re-checking of sensor placement, finger warmth, and motion artifacts; values persistently at or below 90% indicate significant hypoxemia requiring prompt clinical evaluation and consideration of supplemental oxygen therapy.

### Perfusion Index and Optical Signal Quality
Perfusion index (PI) represents the ratio of pulsatile blood flow (AC component) to non-pulsatile static tissue absorption (DC component), expressed as a percentage (commonly 0.2% to 10%). Cold extremities, peripheral vasoconstriction, excessive finger pressure on the LED, or motion can suppress PI below 0.2% and produce unreliable SpO2 or heart rate estimates.

## 2. Resting Heart Rate (Pulse Rate)

In resting adults, typical sinus heart rate falls between 60 and 100 beats per minute (BPM). Values consistently above 100 BPM at rest are termed tachycardia and may reflect fever, dehydration, anxiety, anemia, pain, infection, or cardiac arrhythmia. Values below 60 BPM (bradycardia) can be normal in well-conditioned athletes or during sleep, but when accompanied by dizziness, syncope, or hypotension require medical evaluation.

## 3. Ambient Temperature, Humidity, and Non-Contact IR Skin Temperature

Consumer-grade IoT environmental sensors such as the DHT11 measure ambient room temperature (typical indoor comfort 18°C to 26°C) and relative humidity (recommended indoor comfort 30% to 60% RH). High ambient temperature combined with high relative humidity impairs evaporative cooling and increases heat-stress risk.

Non-contact infrared thermometers such as the MLX90614ESF measure infrared thermal radiation emitted from the outer skin surface (emissivity approximately 0.98) at 1 to 3 cm distance. Skin surface temperature (commonly 32.0°C to 35.5°C on exposed forehead or wrist skin) is physiologically lower and more sensitive to room airflow than internal core body temperature (~36.5°C to 37.5°C oral/tympanic). Therefore, MLX90614 skin surface readings must never be presented as calibrated clinical core fever measurements without clinical confirmation.

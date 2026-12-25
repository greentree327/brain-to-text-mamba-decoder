# Proposal slides (text only)

Early proposal deck for the follow-up study. Images and audio are left out.


## Slide 1

Decoding Intracortical Activity: From Neural Spikes to Speech
Presented by Jackson Cheng

## Slide 2

Experiment SETUP
Cue : A sentence is displayed on the screen.
Action : The participant attempts to speak the sentence (either vocalized or silently).
Prediction : A machine learning model translates the neural activity into text.
Fig 1a – Speech Decoding Setup, Card et al., 2024
example of attempt vocalized , Card et al., 2024

## Slide 3

Data
Participant : A Patient with Amyotrophic lateral sclerosis (ALS)
Neural Interface : 256 intracortical electrodes distributed across 4 regions.
Feature Extraction : Two signals processed in 20ms bins:
Threshold Crossings (–4.5 RMS)
Spike Band Power (Average intensity)
Fig 1b – Electrode Locations, Card et al., 2024

## Slide 4

NOVEL Decoding Engine
Models Used :
Mamba (State Space Model)
GRU (Recurrent Neural Network)
Current Status : Ranks 7th / 463 in Kaggle Brain-to-text ‘25 competition
Fig 1a – Speech Decoding Setup, Card et al., 2024

## Slide 5

Core Challenge : Understanding Biological motor control pathways in speech
Besides accuracy, I want to truly understand the data.
Machine learning finds mathematical patterns, but it ignores the biology.
The electrodes are placed in ventral Precentral Gyrus (vPCG), which contains the motor cortex area for the face and mouth.
I want to perform a Somatotopy -- to map electrodes to actual biological functions, e.g.
If the patient tries to say 'Mum,' I expect the lip area of the cortex to light up.
If they try to say 'Cut,' I expect the tongue root area to light up.

## Slide 6

Key Hypotheses
Different electrode clusters control distinct articulators (muscles).
Example 1 (Lips): Can we link a cluster to Bilabial sounds (B, P, M)?
Example 2 (Tongue): Can we link another cluster to Velar sounds (K, G)?
Neural activity pre-articulates upcoming sounds.
Question: As a phoneme is spoken, can we identify a neural signature preparing the muscles for the next phoneme?
Action words(verbs) activates motor cortex more than abstract words(nouns)
Action words: Concrete verbs (grasp, kick, punch) → Motor cortex simulates muscle movements
Non-action words: Abstract/semantic (table, bus) → Linguistic regions activate; motor cortex quiet

## Slide 7

Statistical Validation - hypothesis 1
Hypothesis 1 : Different electrode clusters control distinct articulators (muscles).
Example 1 (Lips): Can we link a cluster to Bilabial sounds (B, P, M)?
Example 2 (Tongue): Can we link another cluster to Velar sounds (K, G)?
Step 1 : Use all electrodes to train One-vs-Rest classification models
Record accuracy for each phoneme class (bilabial /p,b,m/, velar /k,g/,)
Step 2 : Retrain the model with reduced electrode clusters
Accuracy drop reveals electrode-to-articulator mapping
Step 3 : Can a model predict which electrode clusters will activate for a given phoneme class?

## Slide 8

Statistical Validation - hypothesis 2
Hypothesis 2 : Neural activity pre-articulates upcoming sounds.
Question: As a phoneme is spoken, can we identify a neural signature preparing the muscles for the next phoneme?
Step 1 : Use all electrodes for training
Step 2 : Retrain the lookahead model with reduced electrode clusters
Accuracy drop reveals electrode to pre-planning mapping
Training Data
Target label
Baseline Model
Current electrode data
Current phoneme
Lookahead Model
same
Next phoneme

## Slide 9

Statistical Validation - hypothesis 3
Hypothesis 3 : Action words(verbs) activates motor cortex more than abstract words(nouns)
Extensive fMRI research demonstrates that action-related words recruit motor and premotor cortex more strongly than non-action words.
Step 1 : Use all electrodes for training
Step 2 : Compare classification accuracy across electrode clusters
Action words: expect highest accuracy in motor/premotor clusters
Non-action words: expect evenly-distributed behavior across all clusters
Step 3 : Quantify "motor bias" as: (motor cluster accuracy) - (non-motor cluster accuracy)
Training Data
Target label
Baseline Model
Current electrode data
Action vs non-action words

## Speaker notes 1

Nick Ramsey's high-density ECoG work (Utrecht Brain Center, 2017) demonstrated that most informative electrodes cluster along the central sulcus, with individual phonemes activating distinct but overlapping cortical foci corresponding to required articulator muscle groups. Vowels /u/ and /a:/ were least distinguishable due to similar lip positioning.
Extra Research Question: Can a model predict which electrode clusters will activate for a given phoneme?
7

## Speaker notes 2

ok I got it, I can have a baseline target phonemes, and I dont really need to shift the data, I just make the current data to predict the subsequent different phonemes, and I check for which brain region activates the most while trying to predict the next phonemes, and I repeat the experiment by using the second-next phonemes, third-next phonemes, next-word phonemes, ..., to see if the accuracy is weaker or not, or does the same region electrode clusters consistently activates
8

## Speaker notes 3

from the theoretical side in neuroscience literature, Motor cortex should be necessary for action word processing, as Embodied Cognition Theory says: "Meaning is grounded in motor experience. Understanding 'grasp' involves simulating the motor act of grasping.“
If motor bias is significant, that means hypothesis 3 stands
9

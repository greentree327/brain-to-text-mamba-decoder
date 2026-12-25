# Decoding speech from the brain on a single GPU

Speaking script, about 20 minutes. Text in [brackets] is for you to fill in or is a slide cue. It is not spoken.

---

## Opening (1 min)

Good morning, and thank you for having me. I'm [name].

Imagine you know exactly what you want to say, but your muscles no longer let you say it. That is the reality for many people with ALS. A speech brain-computer interface tries to give that ability back by reading the attempt to speak directly from the brain.

Today I'll cover two things. First, a project I'm proud of: a system that turns brain signals into sentences, which placed 7th out of 463 teams in the Kaggle Brain-to-Text '25 competition. Second, the hardest problem inside that project, which was overfitting. There I'll spend more time on how I worked than on what I ended up with, including the parts that failed.

This was a team of five. My own part was [your part, for example: training the Mamba models, the language model, the final pipeline].

---

## Part 1: The achievement (about 9 min)

### The problem (2 min)

[Slide: signal in, sentence out]

The data comes from one participant with electrodes implanted in the speech area of the brain. The participant tries to say a sentence, and we record 512 numbers for every short slice of time. Our job is to output the sentence. The score is word error rate, the percentage of words we get wrong, so lower is better.

Three things make this hard.

First, there is little data. There are 45 recording sessions, and the signal changes from day to day over about 20 months.

That means a model that works well on Monday's signal can fail on Friday's.

Second, there are no timing labels. We know what the sentence was, but not when each sound happened. Because the participant cannot speak clearly, we cannot simply line the signal up with an audio recording.

Third, resources. We had one A100 GPU on Google Colab. The strongest language model provided for the competition, a 5-gram model, needs about 300 gigabytes of memory. We could not load it.

So the real question was: how accurate can we be when we cannot simply use bigger tools?

### The method (5 min)

[Slide: four-stage pipeline]

Our system has four stages.

**Stage one: brain signals to phonemes.** Phonemes are the basic sounds of English. The word "cat", for example, is three phonemes: K, A, T. We predict phonemes instead of words because there are only about 40 of them, so even a small dataset contains many examples of each. We trained neural networks with CTC loss, which learns the alignment between signal and sounds by itself, so we don't need timing labels. Each recording day also gets its own small input layer, which corrects for that day's change in the signal. The usual choice is a GRU, a recurrent network. I moved to Mamba, a newer sequence model, and ran it in both directions. I also initialised it to prefer short memory, because a phoneme is a local event. I call this a soft window.

At this point the output is a stream of sounds, with mistakes. If you read it aloud, you could often guess the sentence, but it is not text yet.

**Stage two: phonemes to words.** Here we need to know which word sequences are likely in English. An n-gram model does this by counting: after these three words, how often does this fourth word appear? Since the 5-gram model didn't fit, we trained our own 4-gram model on about 1.5 billion words of text. Building it took under 40 minutes, and it needs about 19 gigabytes of memory instead of 300. We gave up some context and got a model that runs on the hardware we had.

**Stage three: deciding when not to trust a language model.** This is my favourite part. Most sentences in the test set are normal English, and a large language model helps by choosing the most natural candidate. But about 3 percent of the sentences are random words, such as "set seven mine second palace". A language model will try to repair those into sensible English, and that makes them wrong.

So we added a gate. We score each candidate with the 4-gram model and divide by the number of words. If even the best score is very low, we treat the sentence as random and skip the large language model. On the 1,450 test sentences, the gate caught 36 of the 40 random ones, with one false alarm.

**Stage four: combining models.** We averaged the outputs of similar models, and each group proposed a sentence. When the groups disagreed, which happened on about 20 percent of sentences, a 7-billion-parameter language model made the final decision. Usually it picked one of the candidates. Occasionally it combined them.

Here is a real example. [Slide] Three Mamba groups heard "when he sees it to his vengeance". The fourth heard "immanence". Only the GRU heard "advantage". A simple majority vote would have chosen "vengeance". The language model chose "advantage". We don't have the true sentence for this one, but only one version is natural English.

That example shows why we kept a different kind of model in the mix. It also shows the risk: we are letting a language model overrule the majority. So we only allowed this step on sentences that had passed the gate.

Finally, we let the models adapt. They took their own most confident predictions on the new data and trained on them briefly, with a very small learning rate. This is another answer to the problem of the signal changing over time.

### The impact (2 min)

[Slide: public leaderboard 4.45% → 2.79% → 1.85%, then private leaderboard 2.99%]

During the competition we could see a public score. There, our first single GRU had a word error rate of 4.45 percent. Our best single Mamba reached 2.79, and the full system reached 1.85.

The final ranking uses a private part of the test set that nobody could see. On that part we scored 2.99 percent, or about one wrong word in 33. That is the number I trust, and it placed us 7th out of 463 teams.

Two notes of caution. The Mamba score also used better fine-tuning and decoding, so that gain is not from the architecture alone. And the gap between 1.85 and 2.99 matters. The private sentences may be harder, but we also chose between versions by looking at the public score, so part of that improvement was probably fitted to it. That is a form of overfitting too, and overfitting is the subject of my second part.

We published the code and a write-up so that others can build on it.

What I value most is not one number. It is that every stage came from asking what the constraint was really telling us. No memory for the big language model led us to build our own. Random sentences that broke the language model led us to the gate.

There are limits. This is one participant, and it was tested offline. Because the model reads the signal in both directions, it needs the whole sentence before it can answer, so it could not run live as it is. But it shows that strong decoding does not require a huge machine, and that matters if this technology is ever going to leave the lab.

---

## Part 2: The challenge (about 9 min)

### The symptom (1.5 min)

[Slide: training loss, validation loss and phoneme error rate on one time axis]

The biggest challenge was overfitting, and at first I wasn't sure how to even measure it.

This is the training run of our GRU baseline. Training loss goes almost to zero. Validation loss reaches its best point after 8,000 steps and then gets worse for the rest of training. The textbook answer is to stop at step 8,000.

But look at the phoneme error rate, the thing we actually care about. It keeps improving until the very end, at step 120,000.

So my two measurements disagreed. My explanation is that the model becomes overconfident. Its few mistakes get a very large penalty, so the loss rises even while the number of mistakes falls.

Here is an analogy. A student answers 100 questions. In week one they get 20 wrong, but they say "I'm not sure". In week ten they get only 10 wrong, but they are completely certain every time. The error rate says they improved. The loss says they got worse, because it punishes confident mistakes.

My first decision was therefore about measurement. I selected models by phoneme error rate, not by loss. I also tracked how often the model outputs "blank" and how confident it is, so I could see problems that one number would hide.

### The obvious fixes failed (1.5 min)

[Slide: table of failed experiments]

The GRU baseline had a phoneme error rate of 8.98 percent. I tried the ideas you would expect. Adding convolution layers gave 9.3 percent. A penalty on overconfidence gave 9.1. Dropping whole channels gave 9.2. Training more on difficult samples gave 11.7. None of them beat the baseline. Today I would call some of these a tie rather than a loss, and I'll explain why in a few minutes.

A full run took between 6 and 23 hours, so each wrong guess was expensive. I had been picking techniques from a list. I needed to ask a better question: where in the network is the memorising happening?

### Finding the location (2.5 min)

[Slide: the Mamba ladder. First version 10.3, wider layers 10.4, dropout and larger memory 9.7, stochastic depth 9.7, dropout only 9.6, first layer regularised 8.9]

When I switched to Mamba, it was worse than the GRU: 10.3 percent. I could have dropped it. Instead I treated the parts of the network as suspects.

Was the model too small? I doubled the width inside each layer. 10.4 percent. No help, so capacity was not the problem.

Next I added dropout and doubled the memory inside Mamba at the same time. That gave 9.7 percent. Better, but which of the two did it?

I tried stochastic depth, which randomly skips whole layers during training. 9.7 again. And validation loss was climbing more than ever.

Then I went back to the small memory and kept only the dropout. 9.6 percent. So the larger memory had done nothing. All of the gain came from regularisation, and regularising the later layers seemed to have reached its limit.

That left the part I had been ignoring, because it looked harmless: the very first layer. It takes 14 time steps of 512 channels, more than 7,000 numbers, and compresses them to 768 in one step. That is about five and a half million weights looking directly at noisy brain signals, with no protection at all.

Think about what that layer can do. If one electrode happens to be noisy in a particular way during one sentence, this layer can learn that pattern and use it to recognise the sentence. Everything after it receives information that is already memorised. Dropout in the later layers comes too late.

So I added a nonlinearity and dropout there, and I increased the weight decay. The error dropped from 9.7 to 8.9 percent, the largest single improvement in the whole series. The final validation loss fell from about 38 to 23. For the first time, Mamba matched the GRU.

I want to be honest about this step. I changed several settings together, so I cannot prove that the first layer alone did it. If I did it again, I would change one thing at a time, at least for the steps that matter most.

### Was the improvement real? (2.5 min)

[Slide: distribution of about 40 runs]

I kept tuning, and the numbers kept getting better: 8.9, 8.7, 8.4. It felt like steady progress. Later I trained the same model many times with different random seeds, mainly because I needed several models to combine. Those runs turned out to be the most useful experiment of the project.

There were about 40 runs where the only difference was the seed. The average was 8.4 percent, but individual runs went from 8.0 to 9.2. The standard deviation was 0.2 points.

That changes how I read my own results. If I compare two single runs, they need to differ by almost 0.6 points before I should believe it.

By that rule, the first-layer change survives. It was 0.8 points. The smaller tuning steps after it are not proven.

It also changes how I see the failed experiments. An idea that scored 9.1 against a baseline of 9.0 did not fail. I simply did not learn whether it works.

The hardest one to accept was one of our own ideas, a temporal consistency loss. It encourages the model to treat neighbouring recording days in a similar way. With the same seed, the error went from 8.47 to between 8.33 and 8.37, depending on the strength. I liked that idea, and it makes sense in theory. But the difference is smaller than the noise.

When I compare groups of runs instead of single runs, the later changes taken together give about 0.2 points. So it is a real improvement, but a small one, and I can't say which change deserves the credit.

### Turning noise into an advantage (1 min)

If the seeds disagree with each other, that is a problem for measuring, but it is useful for combining. When I compared the Mamba models, they disagreed on about 11 percent of time steps. When several models make different mistakes, averaging cancels some of them.

So I stopped searching for the one best model and averaged several good ones. On the public score, single Mamba models had a word error rate between 2.8 and 3.0 percent. The best averaged group scored 2.6, and combining groups took us close to 2.2. Averaging had failed earlier with our GRUs, so this was something I had to test, not assume.

---

## Closing (1 min)

[Slide: three lessons]

I took three lessons from this.

First, check the measurement before you fix the model. My loss curve was telling me to stop at step 8,000.

Second, look for where the problem is before choosing a technique. The answer was in the layer I thought was too simple to matter.

Third, know the size of your noise. If I started again, I would run five seeds of the baseline in the first week, before trying any new idea.

Thank you. I'm happy to take questions.

---

# Q&A preparation

**Why Mamba and not a Transformer?**
"I tried a Transformer briefly and it did not converge in 16,000 steps, with an error of 64 percent. That was one short run, so I would not say Transformers don't work here. Mamba trained reliably with my budget."

**Isn't a short window the opposite of what Mamba is good at?**
"It is only a starting point. The parameter is still learned, so the model can lengthen its memory. I did not run a clean comparison with and without it."

**Did you use the test set to tune?**
"Two places to be open about. The gate was checked against sentence-type labels for the test blocks, which say 'random' or 'normal' but not the transcript. And the models adapt on test signals using their own confident predictions, without true labels. For a clinical claim I would want a fresh held-out set."

**Why is your private score so much worse than your public score?**
"I can't separate the causes with the data I have. The two parts contain different sentences, and we made many choices by comparing public scores. Next time I would choose between versions on the validation set and use the public score only as a check."

**How many models are in the final ensemble?**
"Ten Mamba models and four GRUs were loaded. While reviewing the code I found an indentation bug: only the last GRU's answer reached the final vote. So in effect it was ten Mambas and one GRU. The score is real, but three GRUs were wasted compute."

**How did you reduce memory from 300 GB to about 19 GB?**
"By replacing the 5-gram with our own 4-gram. It is a smaller model, not a compressed copy of the big one. KenLM's own estimate for a quantised version was about 3.5 GB, so there was still room to improve."

**Can the language model invent words the person never said?**
"Yes. In the final run it wrote a new combination for 13 sentences out of 1,450. For a competition that is acceptable. For a patient I would show the uncertainty and let the person confirm."

**What would you do next?**
"Fix the GRU bug and measure it, repeat the key ablations with several seeds each, and build a one-directional version that could run live."

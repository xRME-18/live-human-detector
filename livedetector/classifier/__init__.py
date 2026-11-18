"""Speech-sound classifier: Whisper-tiny 768 + 20 timing numbers -> logistic head -> one Vote per 0.5 s endpoint.

  classifier = SpeechSoundClassifier.load(device="mps")    # once per process
  stream = classifier.stream()                             # once per call
  votes = [stream.startup_vote()]
  for block in audio.blocks(call):
      votes += stream.push(block)
"""
from .head import Head, Thresholds, row_state
from .stream import ClassifierStream, EndpointEvidence, SpeechSoundClassifier

__all__ = ["ClassifierStream", "EndpointEvidence", "Head", "SpeechSoundClassifier", "Thresholds", "row_state"]

model = {
    "HyenaLoraForClassifier": "src.models.hyenadna.HyenaLoraForClassifier",
    "NTLoraForClassifier": "src.models.nucleotide_transformer.NTLoraForClassifier",
    "CustomNTLoraForClassifier": "src.models.dna_transformer.CustomNTLoraForClassifier",
    "EvoLoraForClassifier": "src.models.evo.EvoLoraForClassifier",
    "LSTMForClassifier": "src.models.dna_lstm.dna_lstm.LSTMForClassifier",
}

dataset = {
    "GenomicBenchmarkDataset": "src.dataloaders.datasets.genomic_bench_dataset.GenomicBenchmarkDataset",
    "GueDataset": "src.dataloaders.datasets.gue_dataset.GueDataset",
    "ProbioticDataset": "src.dataloaders.datasets.probiotics_dataset.ProbioticDataset",
}

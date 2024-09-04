model = {
    "HyenaLoraForClassifier": "src.models.hyenadna.HyenaLoraForClassifier",
    "HyenaForClassifier": "src.models.hyenadna.HyenaForClassifier",
    "NTLoraForClassifier": "src.models.nucleotide_transformer.NTLoraForClassifier",
    "NTForClassifier": "src.models.nucleotide_transformer.NTForClassifier",
    "JambaForClassifier": "src.models.jamba.model.JambaForClassifier",
    "JambaForMaskML": "src.models.jamba.model.JambaForMaskML",
    "NTForMultiTaskSequence": "src.models.nucleotide_transformer.NTForMultiTaskSequence",
    "SampleTransForClassifier": "src.models.dna_transformer.SampleTransForClassifier",
    "EvoLoraForClassifier": "src.models.evo.EvoLoraForClassifier",
    "EvoForClassifier": "src.models.evo.EvoForClassifier",
    "LucaOneForClassifier": "src.models.lucaone.LucaOneForClassifier",
    "LucaOneLoraForClassifier": "src.models.lucaone.LucaOneLoraForClassifier",
    "LSTMForClassifier": "src.models.dna_lstm.dna_lstm.LSTMForClassifier",
}

dataset = {
    "GenomicBenchmarkDataset": "src.dataloaders.datasets.genomic_bench_dataset.GenomicBenchmarkDataset",
    "GueDataset": "src.dataloaders.datasets.gue_dataset.GueDataset",
    "SpeciesDataset": "src.dataloaders.datasets.species_dataset.SpeciesDataset",
    "MultiTaskGueDataset": "src.dataloaders.datasets.gue_dataset.MultiTaskGueDataset",
    "ProbioticDataset": "src.dataloaders.datasets.probiotics_dataset.ProbioticDataset",
    "ProbioticIntegrationDataset": "src.dataloaders.datasets.probiotics_dataset.ProbioticIntegrationDataset",
    "Hg38Dataset": "src.dataloaders.datasets.hg38_dataset.Hg38Dataset",
}

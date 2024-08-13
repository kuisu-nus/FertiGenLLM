import glob
import os.path
import sys
import unittest
import logging

import pandas as pd
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestBioPy(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = os.path.join(os.path.dirname(__file__), 'demo_data')

    def test_SeqIO(self):
        # test_bio_py.TestBioPy.test_SeqIO
        from Bio import SeqIO
        # read in fasta file
        print("## read in fasta file")
        fasta_file = os.path.join(self.data_dir, 'ls_orchid.fasta')
        for seq_record in SeqIO.parse(fasta_file, "fasta"):
            print("ls_orchid.fasta: ", seq_record.id)
            print(seq_record.description)
            print(repr(seq_record.seq))
            print(len(seq_record))
            break
        all_species = []
        for seq_record in SeqIO.parse(fasta_file, "fasta"):
            all_species.append(seq_record.description.split()[1])
        print("all_species:", all_species)

        print("## read in genbank file")
        gbk_file = os.path.join(self.data_dir, 'NC_005816.gb')
        identifiers = [seq_record.id for seq_record in SeqIO.parse(gbk_file, "genbank")]
        print("ls_orchid.gbk identifiers:", identifiers, f"lens: {len(identifiers)}")
        identifiers = [seq_record.features for seq_record in SeqIO.parse(gbk_file, "genbank")]
        print("ls_orchid.gbk features:", identifiers, f"lens: {len(identifiers)}")

        record_iterator = SeqIO.parse(gbk_file, "genbank")
        first_record = next(record_iterator)
        print(first_record)
        print(first_record.annotations)

    def test_read_gz(self):
        # test_bio_py.TestBioPy.test_read_gz
        import gzip
        from Bio import SeqIO

        with gzip.open(os.path.join(self.data_dir, 'ls_orchid.gbk.gz'), 'rt') as handle:
            print(sum(len(r) for r in SeqIO.parse(handle, "gb")))

    def test_read_ncbi(self):
        # test_bio_py.TestBioPy.test_read_ncbi
        from Bio import Entrez
        from Bio import SeqIO

        Entrez.email = "kuisu.dgut@gmail.com"
        gb_name = "NC_005816"
        # if not os.path.exists(os.path.join(self.data_dir, f"{gb_name}.gb")):
        #     with Entrez.efetch(db="nucleotide", rettype="gbwithparts", retmode="text", id=gb_name) as handle:
        #         with open(os.path.join(self.data_dir, f"{gb_name}.gb"), 'w') as f:
        #             f.write(handle.read())
        # with Entrez.efetch(
        #         db="nucleotide", rettype="fasta", retmode="text", id="NC_005816"
        # ) as handle:
        #     seq_record = SeqIO.read(handle, "fasta")
        # print("%s with %i features" % (seq_record.id, len(seq_record.features)))

        with Entrez.efetch(
                db="nucleotide", rettype="gbwithparts", retmode="text", id=["6273291", "CP044507.1", "6273289"]
        ) as handle:
            for seq_record in SeqIO.parse(handle, "gb"):
                print("%s %s..." % (seq_record.id, seq_record.description[:50]))
                print(f"Sequence length {len(seq_record)}, {len(seq_record.features)} features, from: "
                      f"{seq_record.annotations['source']}")

    def test_read_swissprot(self):
        # test_bio_py.TestBioPy.test_read_swissprot
        from Bio import ExPASy
        from Bio import SeqIO

        with ExPASy.get_sprot_raw("O23729") as handle:
            seq_record = SeqIO.read(handle, "swiss")
        print(seq_record.id)
        print(seq_record.name)
        print(seq_record.description)
        print(repr(seq_record.seq))
        print("Length %i" % len(seq_record))
        print(seq_record.annotations["keywords"])

    def test_read_with_parse(self):
        # test_bio_py.TestBioPy.test_read_with_parse
        from Bio import SeqIO

        gbk_file = os.path.join(self.data_dir, 'ls_orchid.gbk')
        orchid_dict = SeqIO.to_dict(SeqIO.parse(gbk_file, "gb"))
        print("gbk_file_keys: \n", orchid_dict.keys())

        fasta_file = os.path.join(self.data_dir, 'ls_orchid.fasta')

        def get_accession(record):
            """e.g. gi|2765613|emb|Z78488.1|PTZ78488" -> Z78488.1"""
            parts = record.id.split("|")
            assert len(parts) == 5 and parts[0] == "gi", parts
            return parts[3]

        orchid_dict = SeqIO.to_dict(SeqIO.parse(fasta_file, "fasta"), key_function=get_accession)
        print("fasta_file_keys: \n", orchid_dict.keys())

    def test_write_fasta(self):
        # test_bio_py.TestBioPy.test_write_fasta
        from Bio.Seq import Seq
        from Bio import SeqIO
        from Bio.SeqRecord import SeqRecord

        save_path = os.path.join(self.data_dir, 'test_write.faa')
        rec1 = SeqRecord(Seq("MMYQQGCFAGGTVLRLAKDLAENNRGARVLVVCSEITAVTFRGPSETHLDSMVGQALFGD" \
                             + "GAGAVIVGSDPDLSVERPLYELVWTGATLLPDSEGAIDGHLREVGLTFHLLKDVPGLISK" \
                             + "NIEKSLKEAFTPLGISDWNSTFWIAHPGGPAILDQVEAKLGLKEEKMRATREVLSEYGNM" \
                             + "SSAC"),
                         id="gi|14150838|gb|AAK54648.1|AF376133_1",
                         description="chalcone synthase [Cucumis sativus]")

        rec2 = SeqRecord(Seq("YPDYYFRITNREHKAELKEKFQRMCDKSMIKKRYMYLTEEILKENPSMCEYMAPSLDARQ" \
                             + "DMVVVEIPKLGKEAAVKAIKEWGQ"),
                         id="gi|13919613|gb|AAK33142.1|",
                         description="chalcone synthase [Fragaria vesca subsp. bracteata]")

        rec3 = SeqRecord(Seq("MVTVEEFRRAQCAEGPATVMAIGTATPSNCVDQSTYPDYYFRITNSEHKVELKEKFKRMC" \
                             + "EKSMIKKRYMHLTEEILKENPNICAYMAPSLDARQDIVVVEVPKLGKEAAQKAIKEWGQP" \
                             + "KSKITHLVFCTTSGVDMPGCDYQLTKLLGLRPSVKRFMMYQQGCFAGGTVLRMAKDLAEN" \
                             + "NKGARVLVVCSEITAVTFRGPNDTHLDSLVGQALFGDGAAAVIIGSDPIPEVERPLFELV" \
                             + "SAAQTLLPDSEGAIDGHLREVGLTFHLLKDVPGLISKNIEKSLVEAFQPLGISDWNSLFW" \
                             + "IAHPGGPAILDQVELKLGLKQEKLKATRKVLSNYGNMSSACVLFILDEMRKASAKEGLGT" \
                             + "TGEGLEWGVLFGFGPGLTVETVVLHSVAT"),
                         id="gi|13925890|gb|AAK49457.1|",
                         description="chalcone synthase [Nicotiana tabacum]")
        my_records = [rec1, rec2, rec3]
        SeqIO.write(my_records, save_path, "fasta")

    def test_genome_diagram(self):
        # test_bio_py.TestBioPy.test_genome_diagram
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from Bio.Graphics import GenomeDiagram
        from Bio import SeqIO
        from Bio.SeqFeature import SeqFeature, FeatureLocation

        gb_file = os.path.join(self.data_dir, 'NC_005816.gb')
        record = SeqIO.read(gb_file, "genbank")

        gd_diagram = GenomeDiagram.Diagram(record.id)
        gd_track_for_features = gd_diagram.new_track(1, name="Annotated Features")
        gd_feature_set = gd_track_for_features.new_set()

        for feature in record.features:
            if feature.type != "gene":
                # Exclude this feature
                continue
            if len(gd_feature_set) % 2 == 0:
                color = colors.blue
            else:
                color = colors.lightblue
            gd_feature_set.add_feature(feature, sigil="ARROW",
                                       color=color, label=True,
                                       label_size=14, label_angle=0)

        # I want to include some strandless features, so for an example
        # will use EcoRI recognition sites etc.
        for site, name, color in [("GAATTC", "EcoRI", colors.green),
                                  ("CCCGGG", "SmaI", colors.orange),
                                  ("AAGCTT", "HindIII", colors.red),
                                  ("GGATCC", "BamHI", colors.purple)]:
            index = 0
            while True:
                index = record.seq.find(site, start=index)
                if index == -1: break
                feature = SeqFeature(FeatureLocation(index, index + len(site)))
                gd_feature_set.add_feature(feature, color=color, name=name,
                                           label=True, label_size=10,
                                           label_color=color)
                index += len(site)

        gd_diagram.draw(format="linear", pagesize='A4', fragments=4,
                        start=0, end=len(record))
        gd_diagram.write("plasmid_linear_nice.svg", "SVG")

        gd_diagram.draw(format="circular", circular=True, pagesize=(20 * cm, 20 * cm),
                        start=0, end=len(record), circle_core=0.5)
        gd_diagram.write("plasmid_circular_nice.svg", "SVG")
        print("save result")

    def test_excel_to_pkl(self):
        # test_bio_py.TestBioPy.test_excel_to_pkl
        import pandas as pd
        import pickle
        import numpy as np

        from Bio import SeqIO

        # 根据提供的excel, 将文件转为pkl保存
        probiotic_static_file = os.path.join(self.data_dir, 'Probiotic_record.csv')
        probiotic_static_df = pd.read_csv(probiotic_static_file, encoding='utf-8')
        print(probiotic_static_df.head())

        ncbi_gb_id = []
        for index, col in probiotic_static_df.iterrows():
            os.makedirs(os.path.join(self.data_dir, col["Type"]), exist_ok=True)
            save_path = os.path.join(self.data_dir, col["Type"], col["ID"] + '.pkl')
            gb_file = os.path.join(self.data_dir, col["Type"], col["ID"] + '.gb')
            if os.path.exists(gb_file):
                orchid_dict = SeqIO.to_dict(SeqIO.parse(gb_file, "genbank"))
                with open(save_path, 'wb') as f:
                    pickle.dump(orchid_dict, f)
            else:
                ncbi_gb_id.append(col["ID"])

"""
collect_sharealike: the parsing functions of the collectors of share-alike sources, on small
inputs that carry the real column names (header lines and rows copied from the files of
2026-11-29). No network.
"""

import gzip
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import collect_common as CC  # noqa: E402
import collect_sharealike as S  # noqa: E402
import fetch_sources_d as RUN  # noqa: E402

DAY, HOUR = 86400, 3600


def read(text: str, sep: str = ";") -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str)


def channels(item) -> dict:
    return {c[0]: c for c in item["channels"]}


# ---------------------------------------------------------------- shared
def test_rows_go_on_a_grid_and_are_added_three_ways():
    item = [1, 0, 0, 0, 0, 1]
    slot = [7, 10, 10, 12, 10, 9]
    chan = [0, 0, 0, 0, 1, 0]
    value = [5, 1, np.nan, 3, 8, 4]
    specs = [("a", "n", "target"), ("b", "", "past")]
    got = list(S.grid_channels(item, slot, chan, value, ["x", "y"], specs, HOUR, origin=7))
    assert [it["id"] for it in got] == ["x", "y"] and got[0]["start"] == 7 + 10 * HOUR and got[1]["start"] == 7 + 7 * HOUR
    x = channels(got[0])
    np.testing.assert_array_equal(x["a"][1], [1, np.nan, 3])           # a missing value counts for nothing
    np.testing.assert_array_equal(x["b"][1], [8, np.nan, np.nan])      # a slot without a row is a hole
    assert x["a"][2:] == ("n", "target") and x["b"][3] == "past"
    np.testing.assert_array_equal(channels(got[1])["a"][1], [5, np.nan, 4])
    strict = list(S.grid_channels(item, slot, chan, value, ["x", "y"], specs, HOUR, how="all"))
    np.testing.assert_array_equal(channels(strict[0])["a"][1], [np.nan, np.nan, 3])   # one of the two is missing
    mean = list(S.grid_channels([0, 0], [3, 3], [0, 0], [1, 2], ["x"], specs, HOUR, how="mean"))
    np.testing.assert_array_equal(mean[0]["channels"][0][1], [1.5])


def test_counts_written_only_when_positive_are_zero_where_the_site_has_another_row():
    # channel 0 at slots 2 and 6, channel 1 at slots 0, 3, 4, 8; nothing at 1, 5, 7
    got = list(S.grid_channels([0] * 6, [2, 6, 0, 3, 4, 8], [0, 0, 1, 1, 1, 1], [9, 9, 1, 1, 1, 1], ["s"],
                               [("a", "", ""), ("b", "", "")], HOUR, zero_inside=True))
    a, b = channels(got[0])["a"][1], channels(got[0])["b"][1]
    np.testing.assert_array_equal(a, [np.nan, np.nan, 9, 0, 0, np.nan, 9, np.nan, np.nan])   # 0 only inside its own span
    np.testing.assert_array_equal(b, [1, np.nan, 0, 1, 1, np.nan, 0, np.nan, 1])


def test_a_portal_that_answers_gzip_unasked_is_read():
    assert S._plain(gzip.compress(b'{"a": 1}')) == b'{"a": 1}' and S._plain(b"plain") == b"plain"


def test_every_collector_is_listed_with_a_one_line_docstring():
    for name, f in S.FETCHERS.items():
        assert RUN.FETCHERS[name] is f
        assert f.__doc__ and "\n" not in f.__doc__.strip(), name
    assert {S.ODBL, S.BY_SA} == {"ODbL-1.0", "CC-BY-SA-4.0"}


# ---------------------------------------------------------------- ticket validations, Île-de-France
def test_the_yearly_archives_are_found_in_the_file_field():
    payload = {"total_count": 2, "results": [
        {"annee": "2015", "reseau_ferre": {"filename": "data-rf-2015.zip", "format": "zip", "url": "https://x/files/85a9"}},
        {"annee": "2022", "reseau_ferre": {"filename": "data-rf-2022.zip", "format": "zip", "url": "https://x/files/2a6a"}},
        {"annee": "2030", "reseau_ferre": None}]}
    assert S.idfm_files(payload, "reseau_ferre") == {2015: "https://x/files/85a9", 2022: "https://x/files/2a6a"}


# data-rf-2016/2016S1_NB_FER.txt (tabs, counts padded), data-rf-2015/2015S1_NB_FER.csv (semicolons, masked counts),
# the export of the first quarter of 2026 (reference before the label, as a decimal), 2023_S2 (UTF-16, new categories)
RAIL_TAB = ("JOUR\tCODE_STIF_TRNS\tCODE_STIF_RES\tCODE_STIF_ARRET\tLIBELLE_ARRET\tID_REFA_LDA\tCATEGORIE_TITRE\tNB_VALD\r\n"
            "01/01/2016\t100\t110\t1\tPORTE MAILLOT\t71379\tAMETHYSTE\t        115\r\n"
            "01/01/2016\t100\t110\t1\tPORTE\tMAILLOT\t71379\tAUTRE TITRE\t         43\r\n")
RAIL_SEMI = ("JOUR;CODE_STIF_TRNS;CODE_STIF_RES;CODE_STIF_ARRET;LIBELLE_ARRET;ID_REFA_LDA;CATEGORIE_TITRE;NB_VALD\r\n"
             "01/01/2015;100;110;1;PORTE MAILLOT;71379;NAVIGO;117\r\n"
             "01/01/2015;100;110;1;PORTE MAILLOT;71379;TST;Moins de 5\r\n"
             "02/01/2015;100;110;001;PORTE MAILLOT;?;NAVIGO;90\r\n")
RAIL_EXPORT = ("﻿jour;code_stif_trns;code_stif_res;code_stif_arret;ida;libelle_arret;categorie_titre;nb_vald\r\n"
               "2026-01-12;800;854;517;64405.0;MARLY LE ROI;Autres titres;10\r\n"
               "2026-01-12;800;854;527;65827.0;MAURECOURT;Contrat Solidarité Transport;55\r\n"
               "2026-01-12;100;110;1;71379.0;PORTE MAILLOT;Forfait Navigo;469\r\n")
SURFACE = ("JOUR;CODE_STIF_TRNS;CODE_STIF_RES;CODE_STIF_LIGNE;LIBELLE_LIGNE;ID_GROUPOFLINES;CATEGORIE_TITRE;NB_VALD\r\n"
           "01/01/2015;2;2;3;CHOISY-LE-ROI (Gare RER)  - VILLENEUVE-ST-GEORGES (VSG gare RER);A00002;AMETHYSTE;170\r\n"
           "01/01/2015;-1;ND ;ND ;LIGNE NON DEFINIE;A00000;FGT;202\r\n")


def test_a_label_that_holds_the_separator_does_not_shift_the_columns():
    table = S.idfm_table(RAIL_TAB)
    assert list(table.columns)[:2] == ["JOUR", "CODE_STIF_TRNS"] and len(table) == 2
    assert table["LIBELLE_ARRET"].tolist() == ["PORTE MAILLOT", "PORTE\tMAILLOT"]
    assert table["ID_REFA_LDA"].tolist() == ["71379", "71379"] and table["NB_VALD"].str.strip().tolist() == ["115", "43"]
    assert S.idfm_table(S._decode(RAIL_TAB.encode("utf-16")))["CATEGORIE_TITRE"].tolist() == ["AMETHYSTE", "AUTRE TITRE"]
    assert S._decode("Solidarité".encode("cp1252")) == "Solidarité" == S._decode("Solidarité".encode("utf-8"))


def test_days_are_read_in_the_four_ways_the_files_write_them():
    days = S.idfm_days(["01/07/2023", "01/01/25", "2026-01-12", "45658", "31/02/2020", "Total", None])
    first = lambda d: CC.seconds(d) // DAY
    assert days[:4].tolist() == [first("2023-07-01"), first("2025-01-01"), first("2026-01-12"), first("2025-01-01")]
    assert (days[4:] == S.NO_DAY).all()


def test_rail_rows_keep_the_mask_and_join_the_categories_that_kept_their_name():
    rows = S.idfm_rows(S.idfm_table(RAIL_SEMI), "rail")
    assert rows["place"].tolist() == ["100_110_1"] * 3 and rows["ref"].tolist() == ["71379", "71379", ""]   # "001" is 1, "?" is no reference
    assert rows["count"].tolist()[:1] == [117.0] and np.isnan(rows["count"][1]) and rows["count"][2] == 90   # "Moins de 5" is a hole
    new = S.idfm_rows(S.idfm_table(S._decode(RAIL_EXPORT.encode("utf-8"))), "rail")
    assert new["ref"].tolist() == ["64405", "65827", "71379"] and new["place"][2] == "100_110_1"
    name = lambda r: [S.IDFM_CHANNELS[k] for k in r["title"]]
    assert name(rows) == ["navigo", "tst", "navigo"]
    assert name(new) == ["autres_titres", "contrat_solidarite_transport", "navigo"]     # TST is not joined to it
    with pytest.raises(ValueError, match="never seen"):
        S.idfm_rows(S.idfm_table(RAIL_SEMI.replace("TST", "PASS NAVIGO LIBERTE")), "rail")
    with pytest.raises(ValueError, match="columns"):
        S.idfm_rows(S.idfm_table(SURFACE), "rail")
    renamed = S.idfm_table(RAIL_SEMI.replace("JOUR;", "Date;").replace("ID_REFA_LDA", "ID_ZdC"))   # 2025_T2_NB_FER.xlsx, 2025_T1
    assert S.idfm_rows(renamed, "rail")["day"].tolist() == rows["day"].tolist()


def test_counts_with_a_space_between_the_thousands_are_numbers_and_an_unknown_text_is_an_error():
    # data-rf-2024/2024_T3_NB_FER.txt: 01/07/24	100	110	1	PORTE MAILLOT	71379	Autres titres	2 093
    got = S.idfm_counts(["208", "2 093", "10\u00a0205", "        115", "Moins de 5", "", None, "12.0"])
    assert got[:4].tolist() == [208, 2093, 10205, 115] and np.isnan(got[4:7]).all() and got[7] == 12
    with pytest.raises(ValueError, match="not numbers"):
        S.idfm_counts(["208", "n.d."])
    with pytest.raises(ValueError, match="not numbers"):
        S.idfm_rows(S.idfm_table(RAIL_SEMI.replace(";117", ";1,5")), "rail")


def test_the_lines_the_validators_could_not_name_are_left_out():
    rows = S.idfm_rows(S.idfm_table(SURFACE), "surface")
    assert rows["place"].tolist() == ["A00002"] and rows["count"].tolist() == [170.0]
    again = S.idfm_rows(S.idfm_table(SURFACE.replace("ID_GROUPOFLINES", "ID_GROUPOFLIGNE")), "surface")   # the name in some years
    assert again["place"].tolist() == ["A00002"]


def test_a_stop_code_shared_by_several_places_gives_one_item_per_place():
    places = ["100_110_1", "100_110_1", "800_800_48090", "800_800_48090", "800_800_48090", "800_854_517"]
    refs = ["71379", "", "73731", "64589", "", ""]
    assert S.stop_keys(places, refs) == ["100_110_1", "100_110_1", "800_800_48090_73731", "800_800_48090_64589", None,
                                         "800_854_517"]


def test_validations_become_one_item_per_stop_with_a_channel_per_category():
    rows = pd.concat([S.idfm_rows(S.idfm_table(RAIL_SEMI), "rail"),
                      S.idfm_rows(S.idfm_table(S._decode(RAIL_EXPORT.encode("utf-8"))), "rail")])
    codes, names = pd.factorize(rows["place"], sort=True)
    specs = [(n, "validations", "target") for n in S.IDFM_CHANNELS]
    items = {it["id"]: it for it in S.grid_channels(codes, rows["day"], rows["title"], rows["count"], list(names), specs, DAY)}
    stop = channels(items["100_110_1"])
    assert items["100_110_1"]["start"] == CC.seconds("2015-01-01") and len(stop["navigo"][1]) == 4030
    assert stop["navigo"][1][[0, 1, 4029]].tolist() == [117, 90, 469] and stop["navigo"][3] == "target"
    assert np.isnan(stop["tst"][1]).all()
    assert S._quarters([CC.seconds("2015-01-01") // DAY, CC.seconds("2026-06-30") // DAY]) == {(2015, 1), (2026, 2)}


def xlsx(shared, rows) -> bytes:
    """A workbook written the way the 2025 archives are: shared strings, numbers as written."""
    strings = "".join(f"<si><t>{s}</t></si>" for s in shared)
    sheet = "".join(f'<row r="{r}" spans="1:8" x14ac:dyDescent="0.3">' + "".join(cells) + "</row>"
                    for r, cells in enumerate(rows, 1))
    book = io.BytesIO()
    with zipfile.ZipFile(book, "w") as z:
        z.writestr("xl/sharedStrings.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<sst xmlns="http://'
                   f'schemas.openxmlformats.org/spreadsheetml/2006/main" count="9" uniqueCount="9">{strings}</sst>')
        z.writestr("xl/worksheets/sheet1.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<worksheet>'
                   f'<dimension ref="A1:H3"/><sheetData>{sheet}</sheetData></worksheet>')
    return book.getvalue()


def test_a_workbook_is_read_without_a_spreadsheet_library():
    # <c r="A1" s="1" t="s"><v>0</v></c> ... <c r="A2" t="s"><v>8</v></c> ... <c r="H2"><v>5</v></c>  (2025_T1_NB_SURFACE.xlsx)
    shared = ["JOUR", "CODE_STIF_TRNS", "CODE_STIF_RES", "CODE_STIF_LIGNE", "LIBELLE_LIGNE", "ID_GROUPOFLINES",
              "CATEGORIE_TITRE", "NB_VALD", "01/01/25", "003", "A00985", "Contrat Solidarité Transport", "B &amp; C"]
    head = [f'<c r="{c}1" s="1" t="s"><v>{k}</v></c>' for k, c in enumerate("ABCDEFGH")]
    row = lambda r, n: ([f'<c r="A{r}" t="s"><v>8</v></c>', f'<c r="B{r}" t="s"><v>9</v></c>', f'<c r="C{r}" t="s"><v>9</v></c>',
                         f'<c r="D{r}" t="s"><v>9</v></c>', f'<c r="E{r}" t="s"><v>12</v></c>', f'<c r="F{r}" t="s"><v>10</v></c>',
                         f'<c r="G{r}" t="s"><v>11</v></c>'] + ([f'<c r="H{r}"><v>{n}</v></c>'] if n else [f'<c r="H{r}" s="1"/>']))
    table = S.xlsx_table(xlsx(shared, [head, row(2, 26), row(3, None)]))
    assert list(table.columns) == shared[:8] and table.shape == (2, 8)
    assert table.iloc[0].tolist() == ["01/01/25", "003", "003", "003", "B & C", "A00985", "Contrat Solidarité Transport", "26"]
    assert table["NB_VALD"].tolist() == ["26", ""]                      # an empty cell is an empty string
    rows = S.idfm_rows(table, "surface")
    assert rows["place"].tolist() == ["A00985"] * 2 and rows["day"][0] == CC.seconds("2025-01-01") // DAY
    assert rows["count"][0] == 26 and np.isnan(rows["count"][1])


# ---------------------------------------------------------------- Paris: road counters
# trafic_capteurs_2025_W42_20251022_20251029.txt
ROAD = ('iu_ac;libelle;iu_nd_amont;libelle_nd_amont;iu_nd_aval;libelle_nd_aval;t_1h;q;k;etat_trafic;etat_barre;dessin\r\n'
        '799;Bd_Kellermann;460;Bd_Kellermann-Moulin_Pointe;459;Bd_Kellermann-Damesme;2025-10-22 01:00:00;65.0;;0;3;'
        '"""<PLINE COURBE=""""1""""><PT X=""""601352"""" Y=""""124511""""/></PLINE>"""\r\n'
        '799;Bd_Kellermann;460;Bd_Kellermann-Moulin_Pointe;459;Bd_Kellermann-Damesme;2025-10-22 03:00:00;51.0;0.555;1;3;""\r\n'
        '5;Av_X;1;a;2;b;2025-10-22 01:00:00;;2.5;1;3;""\r\n'
        '6000;Av_Y;1;a;2;b;2025-10-22 02:00:00;7.0;1.0;1;3;""\r\n')


def test_road_rows_go_to_the_arcs_drawn_at_the_hour_they_begin():
    arc, stamp, q, k = S._road_table(io.BytesIO(ROAD.encode()))
    assert arc.tolist() == ["799", "799", "5", "6000"] and stamp[0] == CC.seconds("2025-10-22 01:00:00")
    chosen = np.array([5, 799], dtype=np.int64)                         # arc 6000 was not drawn
    first = CC.seconds("2025-10-22") // HOUR
    at, hour, rows = S.road_hours(arc, stamp, chosen, first, 24)
    assert at.tolist() == [1, 1, 0] and hour.tolist() == [0, 2, 0] and rows.tolist() == [0, 1, 2]   # 01:00 ends hour 0
    dense = np.full((2, 24, 2), np.nan, dtype=np.float32)
    dense[at, hour, 0], dense[at, hour, 1] = q[rows], k[rows]
    items = {it["id"]: it for it in S.road_items(chosen, dense, first * HOUR)}
    a = channels(items["arc799"])
    np.testing.assert_array_equal(a["flow"][1], [65, np.nan, 51])
    np.testing.assert_allclose(a["occupancy"][1], [np.nan, np.nan, 0.555], rtol=1e-6)
    assert a["flow"][2:] == ("veh/h", "target") and a["occupancy"][3] == "past" and items["arc799"]["start"] == first * HOUR
    assert S.road_hours(["x12", "799"], [stamp[0] - 2 * HOUR, stamp[0]], chosen, first, 24)[0].tolist() == [1]   # outside, or no number
    assert S.road_arcs(["x12", "799"]).tolist() == [-1, 799]


# ---------------------------------------------------------------- Paris: bicycle counters
def test_the_hourly_archives_are_told_from_those_of_the_sites():
    att = lambda ident, title: {"href": "h", "metas": {"id": ident, "title": title, "mimetype": "application/zip", "url": "u/" + ident}}
    payload = {"attachments": [att("2018_comptage_velo_donnees_compteurs_csv_zip", "2018_comptage-velo-donnees-compteurs.csv.zip"),
                               att("2018_comptage_velo_donnees_sites_comptage_csv_zip", "2018_comptage-velo-donnees-sites-comptage.csv.zip"),
                               att("2021_comptage_velo_donnees_compteurs_csv_zip", "2021-comptage-velo-donnees-compteurs.csv.zip"),
                               att("2025_comptage_velo_donnees_compteurs_zip", "2025-comptage-velo-donnees-compteurs.zip")]}
    assert S.bike_archives(payload) == {2018: "u/2018_comptage_velo_donnees_compteurs_csv_zip",
                                        2021: "u/2021_comptage_velo_donnees_compteurs_csv_zip",
                                        2025: "u/2025_comptage_velo_donnees_compteurs_zip"}


def test_bicycle_stamps_go_to_utc_whatever_the_year_writes():
    hour = lambda s: CC.seconds(s) // HOUR
    got = S.local_hours(["2018-11-29T01:00:00+01:00", "2024-01-02 19:00:00.000 +0100", "2025-05-06 14:00:00.000 +0200",
                         "2016-01-01T00:00:00", "2022-07-01T08:00:00", None, "soon"])
    assert got[:5].tolist() == [hour("2018-11-29 00:00"), hour("2024-01-02 18:00"), hour("2025-05-06 12:00"),
                                hour("2015-12-31 23:00"), hour("2022-07-01 06:00")]
    assert (got[5:] == S.NO_DAY).all()
    # the local clock of 2022: 02:00 does not exist on 27 March (written with a 0), and holds two hours on 30 October
    changes = S.local_hours(["2022-03-27T01:00:00", "2022-03-27T02:00:00", "2022-03-27T03:00:00",
                             "2022-10-30T01:00:00", "2022-10-30T02:00:00", "2022-10-30T03:00:00"])
    assert changes.tolist() == [hour("2022-03-27 00:00"), S.NO_DAY, hour("2022-03-27 01:00"),
                                hour("2022-10-29 23:00"), S.NO_DAY, hour("2022-10-30 02:00")]


# 2020: Identifiant du compteur;Nom du compteur;Identifiant du site de comptage;Nom du site de comptage;Comptage horaire;
#       Date et heure de comptage;Date d'installation du site de comptage;Lien vers photo du site de comptage;Coordonnées géographiques
# 100003096-353242251;97 avenue Denfert Rochereau SO-NE;100003096;97 avenue Denfert Rochereau;12.0;2020-01-01T01:00:00+01:00;2012-02-22;https://...jpg;48.83511,2.33338
def test_a_bicycle_counter_is_its_name_and_its_sensors_are_added():
    frame = pd.DataFrame({"id": ["100036719-104036719", "100036719-102036719", "100036719-104036719", "100036719-104036719",
                                 "102036719-100036719", None],
                          "name": ["18 quai de l'Hôtel de Ville NO-SE", "18 quai de l'Hôtel  de Ville NO-SE",
                                   "18 quai de l'Hôtel de Ville NO-SE", "18 quai de l'Hôtel de Ville NO-SE",
                                   "18 Quai de l'Hôtel de Ville NO-SE", None],
                          "count": ["12.0", "3", "12.0", None, "5", "7"],
                          "stamp": ["2024-01-02 19:00:00.000 +0100", "2024-01-02 19:00:00.000 +0100", "2024-01-02 19:00:00.000 +0100",
                                    "2024-01-02 20:00:00.000 +0100", "2024-01-02 20:00:00.000 +0100", "2024-01-02 20:00:00.000 +0100"]})
    rows = S.bike_rows(frame)
    assert set(rows["name"]) == {"18 quai de l'hôtel de ville no-se"} and len(rows) == 4       # the repeated row counts once
    codes, names = pd.factorize(rows["name"], sort=True)
    items = list(S.grid_channels(codes, rows["hour"], np.zeros(len(rows), dtype=np.int8), rows["count"], list(names),
                                 [("count", "bicycles", "target")], HOUR, how="all"))
    assert items[0]["start"] == CC.seconds("2024-01-02 18:00")
    np.testing.assert_array_equal(items[0]["channels"][0][1], [15, np.nan])    # an hour with a sensor missing is a hole


def test_a_bicycle_sensor_at_zero_for_a_week_is_not_counting():
    hours = pd.date_range("2016-01-01", periods=S.BIKE_DEAD_HOURS + 30, freq="h").strftime("%Y-%m-%dT%H:%M:%S")
    night = ["0"] * 5 + ["3"] * (len(hours) - 5)                                # five empty hours, then bicycles
    dead = ["0"] * S.BIKE_DEAD_HOURS + ["2"] + ["0"] * 29                       # installed at the end of the week
    frame = pd.DataFrame({"id": ["100044494-SC"] * len(hours) + ["100003097-SC"] * len(hours),
                          "name": ["10 avenue de la Grande Armée SE-NO"] * len(hours) + ["105 rue La Fayette E-O"] * len(hours),
                          "count": dead + night, "stamp": list(hours) * 2})
    rows = S.bike_rows(frame)
    late, live = (rows[rows["name"].str.startswith(k)] for k in ("10 ", "105 "))
    assert len(live) == len(hours) and live["count"].tolist()[:6] == [0, 0, 0, 0, 0, 3]     # a short run of zeros is a count
    assert len(late) == 30 and late["count"].tolist()[:2] == [2, 0]
    assert late["hour"].min() == CC.seconds("2016-01-01") // HOUR - 1 + S.BIKE_DEAD_HOURS


# ---------------------------------------------------------------- Paris: multimodal counts
def test_multimodal_rows_keep_the_eight_modes_inside_the_years_asked():
    # id_trajectoire;id_site;label;t;mode;nb_usagers;voie;sens;trajectoire
    # 10015_1 -> 1;10015;CF0181_101 rue d'Amsterdam;2024-03-30T00:00:00+00:00;Véhicules légers < 3,5t;51;Voie de circulation générale;N-S;1 -> 1
    frame = pd.DataFrame({"id_trajectoire": ["10015_1 -> 1"] * 7 + [None],
                          "t": pd.to_datetime(["2024-03-30T00:00:00+00:00", "2024-03-30T00:00:00+00:00", "2024-03-30T02:00:00+00:00",
                                               "0001-01-02T23:51:00+00:00", "2026-01-13T13:00:00+00:00", "2026-11-01T00:00:00+00:00",
                                               "2011-01-26T22:00:00+00:00", "2024-03-30T00:00:00+00:00"], utc=True, errors="coerce"),
                          "mode": ["Véhicules légers < 3,5t", "Trottinettes + vélos", "Véhicules légers < 3,5t", None, "10030",
                                   "van", "Autobus et autocars", "Vélos"],
                          "nb_usagers": [51, 15, 40, 1, 1, 1, 1, 1]})
    rows = S.multimodal_rows(frame)
    names = list(S.MODES.values())
    assert [names[k] for k in rows["mode"]] == ["light_vehicles", "scooters_and_bicycles", "light_vehicles"]
    assert rows["hour"].tolist() == [CC.seconds("2024-03-30") // HOUR] * 2 + [CC.seconds("2024-03-30 02:00") // HOUR]
    item = next(S.grid_channels([0] * 3, rows["hour"], rows["mode"], rows["users"], ["10015_1 -> 1"],
                                [(n, "users", "target") for n in names], HOUR, zero_inside=True))
    np.testing.assert_array_equal(channels(item)["light_vehicles"][1], [51, np.nan, 40])   # no row at all at 01:00: a hole
    np.testing.assert_array_equal(channels(item)["scooters_and_bicycles"][1], [15, np.nan, np.nan])


# ---------------------------------------------------------------- Nantes, Rennes
def test_car_park_rows_keep_the_kind_of_user_as_written():
    old = read("appellation;horodatage;date_comptage;heure_de_debut_frequentation_occupation;code_type_usager;"
               "occupation_nb_vehicules;idobj;code_parking\n"
               "Cathédrale;2009-12-31T23:00:00+00:00;2010-01-01;00:00;cartes à décompte;0;3652;CAT1\n"
               ";2009-12-31T23:00:00+00:00;2010-01-01;00:00;cartes à décompte;0;;FEY6\n"
               "Decré-Bouffay;2014-12-31T23:00:00+00:00;2015-01-01;00:00;usager tarif horaire;-174;284;DEC1\n")
    rows = S.parking_rows(old)
    assert rows["park"].tolist() == ["3652", "code_FEY6", "284"] and rows["vehicles"].tolist() == [0, 0, -174]
    assert rows["kind"].tolist() == ["cartes_a_decompte", "cartes_a_decompte", "usager_tarif_horaire"]
    assert rows["hour"][0] == CC.seconds("2009-12-31 23:00") // HOUR
    new = read("equipub_id;appellation;horodatage;code_type_usager;occupation_nb_vehicules\n"
               "4914;Prairie de Mauves;2024-12-31T23:00:00+00:00;6;0\n6280;Bas Chantenay;;2;0\n;x;2024-12-31T23:00:00+00:00;2;1\n")
    rows = S.parking_rows(new)
    assert rows["park"].tolist() == ["4914"] and rows["kind"].tolist() == ["type_6"]       # no stamp, no car park: left out


def test_nantes_loops_have_24_hours_a_day_and_the_school_holidays():
    frame = read("boucle_num;jour;00;01;02;03;04;05;06;07;08;09;10;11;12;13;14;15;16;17;18;19;20;21;22;23;total;"
                 "probabilite_presence_anomalie;jour_de_la_semaine;boucle_libelle;dateformat;vacances_zone_b\n"
                 "987;2026-10-25;8;3;4;0;0;1;1;13;46;14;9;10;15;31;16;15;37;51;47;28;10;15;14;13;401;;7;987 - Tremie vers Est;"
                 "2026-10-25;Vacances de la Toussaint\n"
                 "987;2026-10-27;;;;;;;;;;;;;;;;;;;;;;;;;0;Forte;2;987 - Tremie vers Est;2026-10-27;Hors Vacances\n"
                 "672;2026-10-27;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;1;2;25;;2;672 - Pont de Pornic vers Nord;2026-10-27;\n")
    items = {it["id"]: it for it in S.nantes_bike_items(frame)}
    loop = channels(items["loop987"])
    assert items["loop987"]["start"] == CC.seconds("2026-10-25") and len(loop["count"][1]) == 72
    assert loop["count"][1][:3].tolist() == [8, 3, 4] and np.isnan(loop["count"][1][24:]).all()     # no row, then an empty row
    assert loop["school_holiday"][1][[0, 23]].tolist() == [1, 1] and np.isnan(loop["school_holiday"][1][24:48]).all()
    assert loop["school_holiday"][1][48:].tolist() == [0] * 24 and loop["school_holiday"][3] == "known"
    assert channels(items["loop672"])["count"][1][23] == 2 and np.isnan(channels(items["loop672"])["school_holiday"][1]).all()


def test_rennes_counters_are_read_on_the_utc_column():
    frame = read("date;isodate;counts;status;id;name;sens;counter;geo\n"
                 "2020-05-02T22:00:00+00:00;2020-05-02T22:00:00+0200;3;0;100050719;Rennes Rue d'Isly V1;5;Y2H19037896;48.10572, -1.67767\n"
                 "2020-05-03T00:00:00+00:00;2020-05-03T00:00:00+0200;1;0;100050719;Rennes Rue d'Isly V1;5;Y2H19037896;48.10572, -1.67767\n")
    rows = S.counter_rows(frame)
    assert rows["id"].tolist() == ["100050719"] * 2 and rows["count"].tolist() == [3, 1]
    assert rows["hour"].tolist() == [CC.seconds("2020-05-02 22:00") // HOUR, CC.seconds("2020-05-03 00:00") // HOUR]


# ---------------------------------------------------------------- vital signs
def test_only_the_numerics_records_of_the_waveform_database_are_taken():
    index = ["30/3000003/3000003n", "30/3000003/3000003", "30/3000003/3000003_0001", "matched/p00/p000020/p000020-2183-04-28-17-47",
             "33/3310357/3310357n\n", ""]
    assert S.numerics_only(index) == ["30/3000003/3000003n", "33/3310357/3310357n"]


# 3000003n.hea (one value a minute, no baseline, zeros while a line is not connected) and 3310357n.hea (one a second)
HEADER_MINUTE = ("3000003n 4 0.0166666666667/125 3 19:44:07.664\n"
                 "3000003n.dat 16 10/bpm 16 0 0 17429 0 HR\n"
                 "3000003n.dat 16 10/mmHg 16 0 0 9699 0 ABPSys\n"
                 "3000003n.dat 16 1/mmHg 16 0 -32768 10365 0 NBPSys\n"
                 "3000003n.dat 16 1(-32767)/pm 16 0 -32768 547 0 Paced Beat Count\n")
HEADER_SECOND = ("3310357n 3 1 61 17:02:28\n"
                 "3310357n.dat 16 1/bpm 16 0 -32768 6922 0 HR\n"
                 "3310357n.dat 16 647.04624317(-32767)/% 16 0 -32768 9039 0 %SpO2\n"
                 "3310357n.dat 16 10/mmHg 16 0 125 -13706 0 CVP\n"
                 "# Location: ccu\n")


def test_a_header_gives_the_rate_and_the_gain_and_baseline_of_each_signal():
    rate, samples, signals = S.wfdb_header(HEADER_SECOND)
    assert (rate, samples) == (1.0, 61) and [s[4] for s in signals] == ["HR", "%SpO2", "CVP"]
    assert signals[0][:4] == ("16", 1.0, 0, "bpm") and signals[1][1:4] == (647.04624317, -32767, "%")
    assert round(60 * S.wfdb_header(HEADER_MINUTE)[0]) == 1


def test_vital_signs_come_out_one_value_a_minute():
    data = np.array([[742, 0, -32768, 5], [0, 1213, 122, 5], [771, 1220, -32768, 5]], dtype="<i2").tobytes()
    item = S.numerics_item("3000003n", HEADER_MINUTE, data)
    assert item["start"] is None and [c[0] for c in item["channels"]] == ["heart_rate", "abp_systolic", "nbp_systolic"]
    c = channels(item)
    np.testing.assert_allclose(c["heart_rate"][1], [74.2, np.nan, 77.1], rtol=1e-6)        # 0: the lead is off
    np.testing.assert_allclose(c["abp_systolic"][1], [np.nan, 121.3, 122.0], rtol=1e-6)
    np.testing.assert_array_equal(c["nbp_systolic"][1], [np.nan, 122, np.nan])
    assert c["heart_rate"][2:] == ("bpm", "") and c["abp_systolic"][2] == "mmHg"
    second = np.full((61, 3), -32768, dtype="<i2")
    second[:60, 0] = 80
    second[30:60, 0] = 90
    second[60, 0] = 70
    second[:10, 1] = int(round(98 * 647.04624317)) - 32767
    second[:, 2] = 0                                                                       # a central venous pressure of 0 is a reading
    item = S.numerics_item("3310357n", HEADER_SECOND, second.tobytes())
    c = channels(item)
    np.testing.assert_allclose(c["heart_rate"][1], [85, 70])                               # the last minute has one second
    np.testing.assert_allclose(c["spo2"][1], [98, np.nan], atol=1e-3)
    np.testing.assert_array_equal(c["cvp"][1], [0, 0])
    assert S.numerics_item("x", HEADER_SECOND.replace(" 16 ", " 80 "), second.tobytes()) is None       # another sample format
    assert S.numerics_item("x", HEADER_SECOND.replace("3310357n 3 1 61", "3310357n 3 125 61"), second.tobytes()) is None


# ---------------------------------------------------------------- glucose with insulin and meals
def test_glucose_insulin_and_meals_share_a_five_minute_grid():
    glucose = read("date,time,glucose,type,comments\n2014-10-01,19:14:00,10.3,cgm,\n2014-10-01,19:19:00,9.9,cgm,\n"
                   "2014-10-01,19:23:00,9.4,manual,\n2014-10-01,19:24:00,9.8,cgm,\n2014-10-01,19:44:00,9.0,cgm,\n", ",")
    insulin = read("date,time,fast_insulin,slow_insulin,comment\n2014-10-01,10:06:00,7,,\n2014-10-01,19:20:00,6,,\n"
                   "2014-10-01,19:28:00,0,31,\n2014-10-01,19:35:00,,,\n", ",")
    food = read("picture,description,calories,balance,quality,datetime\n"
                "001.jpg,Iceberg lettuce with olive oil and vinegar,357,Unbalance,Good quality,2014:10:01 19:27:49\n"
                "002.jpg,Iceberg lettuce with olive oil and vinegar,357,Unbalance,Good quality,2014:10:01 19:28:10\n"
                "003.jpg,Asiago cheese,190,Unbalance,Good quality,2014:10:01 19:29:59\n"
                "004.jpg,Nothing,,,,2014:10:01 19:40:25\n", ",")
    item = S.d1namo_item("diabetes001", glucose, insulin, food)
    c = channels(item)
    assert item["start"] == CC.seconds("2014-10-01 19:14:00") and c["glucose"][2:] == ("mmol/L", "target")
    np.testing.assert_allclose(c["glucose"][1], [10.3, 9.9, 9.8, np.nan, np.nan, np.nan, 9.0], rtol=1e-6)   # the finger prick is left out
    np.testing.assert_array_equal(c["fast_insulin"][1], [0, 6, 0, 0, np.nan, np.nan, np.nan])    # 0 from the first entry, a hole where no dose is written
    np.testing.assert_array_equal(c["slow_insulin"][1], [0, 0, 0, 31, np.nan, np.nan, np.nan])
    np.testing.assert_array_equal(c["meal_calories"][1], [np.nan, np.nan, np.nan, 547, np.nan, np.nan, np.nan])   # the lettuce once
    assert {c[k][3] for k in ("fast_insulin", "slow_insulin", "meal_calories")} == {"action"}
    assert S.d1namo_item("x", glucose[glucose["type"] == "manual"]) is None
    assert [ch[0] for ch in S.d1namo_item("x", glucose)["channels"]] == ["glucose"]


# ---------------------------------------------------------------- industrial control testbed
def test_attack_labels_are_not_channels_and_their_seconds_are_cut():
    # hai-21.03/test1.csv.gz: time,P1_B2004,...,P2_ASD,...,P4_ST_TT01,attack,attack_P1,attack_P2,attack_P3
    frame = read("time,P1_B2004,P1_FCV01D,P1_FCV01Z,P1_PIT01,P2_ASD,P4_LD,attack,attack_P1,attack_P2,attack_P3\n"
                 "2020-07-07 15:00:00,0.10178,100,99.91608,1.34293,0,464.0661,0,0,0,0\n"
                 "2020-07-07 15:00:01,0.10178,100,99.91608,1.34216,0,464.22888,1,1,0,0\n"
                 "2020-07-07 15:00:03,0.10178,90,99.91608,1.34216,0,464.22888,0,0,0,0\n", ",")
    item, cut = S.hai_item("hai-21.03/test1", frame)
    c = channels(item)
    assert cut == 1 and item["start"] == CC.seconds("2020-07-07 15:00:00") and not [n for n in c if n.lower().startswith("attack")]
    np.testing.assert_array_equal(c["P1_FCV01D"][1], [100, np.nan, np.nan, 90])            # the attack, then a second without a row
    assert c["P1_B2004"][2:] == ("bar", "action") and c["P1_FCV01D"][2:] == ("%", "action")   # a setpoint, a position command
    assert c["P1_FCV01Z"][3] == "target" and c["P1_PIT01"][2:] == ("bar", "target")           # a current position, a measured pressure
    assert c["P2_ASD"][3] == "" and c["P4_LD"][2:] == ("MW", "")                           # not in the manual; a demand of the simulator


def test_the_labels_of_the_last_release_come_from_their_own_table():
    # hai-23.05/hai-test1.csv: timestamp,P1_FCV01D,...,x1001_05_SETPOINT_OUT,... ; label-test1.csv: timestamp,label
    frame = read("timestamp,P1_FCV01D,P2_AutoSD,P3_LH01,x1001_05_SETPOINT_OUT\n2022-08-12 16:00:01,60.99316,119.04872,70,0.05148\n"
                 "2022-08-12 16:00:02,60.93707,119.04872,70,0.05148\n", ",")
    labels = read("timestamp,label\n2022-08-12 16:00:01,0\n2022-08-12 16:00:02,1\n", ",")
    item, cut = S.hai_item("hai-23.05/hai-test1", frame, labels)
    c = channels(item)
    assert cut == 1 and np.isnan(c["P1_FCV01D"][1][1]) and c["P1_FCV01D"][1][0] == np.float32(60.99316)
    assert c["P2_AutoSD"][2:] == ("RPM", "action") and c["P3_LH01"][3] == "action" and c["x1001_05_SETPOINT_OUT"][3] == ""
    with pytest.raises(ValueError, match="label table"):
        S.hai_item("hai-23.05/hai-test1", frame, labels.iloc[:0])
    # label-test2.csv: the stamps have lost their seconds, the rows are still those of the data.
    minutes = read("timestamp,label\n2022-08-12 16:00,1\n2022-08-12 16:00,0\n", ",")
    item, cut = S.hai_item("hai-23.05/hai-test2", frame, minutes)
    assert cut == 1 and np.isnan(channels(item)["P1_FCV01D"][1][0])
    old = read("time;P2_SD01;P3_LH;P3_LT01;attack\n2019-10-29 11:00:00;0;70;32.4689;0\n", ";")      # names of release 20.07
    c = channels(S.hai_item("hai-20.07/test1", old)[0])
    assert c["P2_SD01"][3] == "action" and c["P3_LH"][3] == "action" and c["P3_LT01"][2:] == ("%", "target")

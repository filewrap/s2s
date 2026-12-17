"""Private, narrow Google Sheets control surface. Does not edit the archived tab."""

from datetime import datetime
from ops.cloud import execute, IST, clock
from voice.corpus import Hold

COMMANDS = ["RUN", "PAUSE", "STOP", "SAVE", "VALIDATE", "HALVE_LR", "RESTORE_BEST"]
LABELS = [
    "Last update · IST",
    "Worker",
    "Experiment",
    "Activity",
    "Step",
    "Total steps",
    "Drive step",
    "Epoch",
    "CTC loss",
    "Learning rate",
    "Audio speed ×",
    "GPU",
    "GPU load / memory / °C",
    "Hindi CER",
    "Hinglish CER",
    "English CER",
    "Hindi WER",
    "Hinglish WER",
    "English WER",
    "Blank · HI / MIX / EN",
    "Accepted clips",
    "Review clips",
    "Excluded clips",
    "Last command",
    "Worker ID",
    "Free disk · GB",
    "Clock · IST",
    "Best step",
    "ETA · min",
    "Audio hours · accepted",
]
LOG = [
    "IST",
    "Experiment",
    "Epoch",
    "Step",
    "Hindi CER",
    "Hinglish CER",
    "English CER",
    "Mean CER",
    "Event",
]


def create_tabs():
    req = [
        dict(
            updateSpreadsheetProperties=dict(
                properties=dict(timeZone="Asia/Kolkata", autoRecalc="MINUTE"),
                fields="timeZone,autoRecalc",
            )
        )
    ]
    for sid, title, columns, widths in [
        (353300, "Lab", 2, [166, 242]),
        (353301, "History", 9, [150, 175, 68, 68, 95, 111, 103, 91, 185]),
    ]:
        req.append(
            dict(
                addSheet=dict(
                    properties=dict(
                        sheetId=sid,
                        title=title,
                        gridProperties=dict(
                            rowCount=1000,
                            columnCount=columns,
                            frozenRowCount=2 if columns == 2 else 1,
                            hideGridlines=True,
                        ),
                    )
                )
            )
        )

        def rng(i, j):
            return dict(
                sheetId=sid,
                startRowIndex=i,
                endRowIndex=j,
                startColumnIndex=0,
                endColumnIndex=columns,
            )

        for i, w in enumerate(widths):
            req.append(
                dict(
                    updateDimensionProperties=dict(
                        range=dict(
                            sheetId=sid,
                            dimension="COLUMNS",
                            startIndex=i,
                            endIndex=i + 1,
                        ),
                        properties=dict(pixelSize=w),
                        fields="pixelSize",
                    )
                )
            )
        if columns == 2:
            rows = [
                [
                    "S2S   /   LAB",
                    '=IF(B4="Running",IF((NOW()-B29)*1440>3,"STALE",B4),B4)',
                ],
                ["Command", "PAUSE"],
            ] + [[l, "—"] for l in LABELS]
            rows[3][1] = "Waiting"
            rows[4][1] = "S3.3-A"
            rows[5][1] = "Awaiting Kaggle worker"
            rows.extend(
                [
                    ["HELD   /   25 h", "Step 10,944"],
                    ["Archived CER", "71.88%"],
                    ["Text audit", "308 of 8,811 Hindi flagged"],
                    ["Audio verification", "See worker status above"],
                ]
            )
            req.append(
                dict(
                    setDataValidation=dict(
                        range={**rng(1, 2), "startColumnIndex": 1},
                        rule=dict(
                            condition=dict(
                                type="ONE_OF_LIST",
                                values=[dict(userEnteredValue=v) for v in COMMANDS],
                            ),
                            strict=True,
                            showCustomUi=True,
                        ),
                    )
                )
            )
        else:
            rows = [LOG]

        def cell(value, i):
            header = i in (0, 32)
            bg = 0.08 if header else (0.91 if i == 1 else 0.96 if i % 2 == 0 else 1)
            fg = 1 if header else 0.09
            return dict(
                userEnteredValue={
                    "formulaValue" if value.startswith("=") else "stringValue": value
                },
                userEnteredFormat=dict(
                    backgroundColor=dict(red=bg, green=bg, blue=bg),
                    wrapStrategy="WRAP",
                    verticalAlignment="MIDDLE",
                    textFormat=dict(
                        fontSize=10,
                        bold=header or i == 1,
                        foregroundColor=dict(red=fg, green=fg, blue=fg),
                    ),
                ),
            )

        req.append(
            dict(
                updateCells=dict(
                    start=dict(sheetId=sid, rowIndex=0, columnIndex=0),
                    rows=[
                        dict(values=[cell(v, i) for v in row])
                        for i, row in enumerate(rows)
                    ],
                    fields="userEnteredValue,userEnteredFormat",
                )
            )
        )
        for i, j, height in [(0, len(rows), 29)] + (
            [(5, 6, 76), (26, 27, 52)] if columns == 2 else []
        ):
            req.append(
                dict(
                    updateDimensionProperties=dict(
                        range=dict(
                            sheetId=sid, dimension="ROWS", startIndex=i, endIndex=j
                        ),
                        properties=dict(pixelSize=height),
                        fields="pixelSize",
                    )
                )
            )
    return req


class Board:
    def __init__(self, cloud):
        self.c = cloud
        meta = execute(
            cloud.sheets.get(
                spreadsheetId=cloud.board, fields="sheets(properties(title))"
            )
        )
        names = {s["properties"]["title"] for s in meta["sheets"]}
        if not names.intersection({"Lab", "History"}):
            execute(
                cloud.sheets.batchUpdate(
                    spreadsheetId=cloud.board, body={"requests": create_tabs()}
                )
            )
        elif not {"Lab", "History"} <= names:
            raise Hold("Incomplete dashboard tabs")

    def command(self):
        data = execute(self.c.sheet.get(spreadsheetId=self.c.board, range="Lab!B2"))
        cmd = str((data.get("values") or [[""]])[0][0]).strip().upper()
        return cmd if cmd in COMMANDS else "PAUSE"

    def report(self, values):
        stamp = (
            datetime.now(IST).replace(tzinfo=None) - datetime(1899, 12, 30)
        ).total_seconds() / 86400
        values = {**values, 3: clock(), 29: stamp}
        self.c.cells(
            "Lab!B3", [[values.get(i, "—")] for i in range(3, len(LABELS) + 3)]
        )

    def event(self, phase, epoch, step, metrics, msg):
        vals = (
            [metrics[k]["cer"] for k in ("hi_in", "hinglish", "en_us")]
            if metrics
            else []
        )
        out = [f"{x:.2%}" for x in vals + [sum(vals) / 3]] if vals else ["—"] * 4
        execute(
            self.c.sheet.append(
                spreadsheetId=self.c.board,
                range="History!A:I",
                valueInputOption="RAW",
                body={"values": [[clock(), phase, epoch, step, *out, msg]]},
            )
        )

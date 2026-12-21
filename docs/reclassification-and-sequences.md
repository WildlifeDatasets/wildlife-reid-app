# Opakovaná klasifikace a přepočet sekvencí

Při nasazení aplikujte migrace `0208` a `0209` a načtěte novou verzi v API, jeho Celery workeru a taxon workeru. Reklasifikace nemění ani nerozbaluje vstupní ZIP.

## Migrace a odstranění vstupních ZIPů

V Django Admin otevřete **Original media audit and restoration**. Vyberte jeden upload nebo všechny uploady. Audit zahrne i nedokončené uploady, které zatím nelze migrovat. Akce **Restore selected scope** obnoví originální média, pomocné soubory a položky vyřazené při importu, včetně poškozených médií. Uchovává je v soukromém úložišti s kontrolními součty a dostupnými časovými údaji. Pomocné a vyřazené soubory jsou dostupné v exportu originálů. Záměrně smazaná média se neobnovují. U historické nejednoznačné položky v auditním reportu lze v části **Review unresolved legacy entry** zaznamenat rozhodnutí o zachování nebo dřívějším úmyslném smazání.

Akce **Delete migrated ZIPs** vyžaduje samostatné potvrzení. Znovu porovná uložené originály a další uchovávané položky s ZIPem. Při chybě, nejednoznačné historické položce nebo neúplné migraci ponechá ZIP na disku. Report obsahuje počet odstraněných ZIPů, odhad dodatečného místa a uvolněné místo.

Veřejné ukázkové archivy a vstupní ZIPy testovacího účtu `system_healthcheck` zůstávají dostupné. Běžné dokončené uploady po odstranění ZIPu podporují reklasifikaci podle uložených pozorování a stažení originálů. Starý režim Force init vyžadující původní ZIP je u nich nedostupný. Detekci bounding boxů lze spustit samostatně.

Od migrace databáze `0210` se registrované i pomocné originály ukládají do `media_originals/<ID uploadu>/<původní relativní cesta>`. Jednotlivě přidávaná média používají existující složky `added_<čas>_<kód>`. Akce **Migrate stored paths** v administraci převede již uložené originály ze starého hashovaného nebo přímo používaného pracovního úložiště. Ověří kontrolní součet, odmítne konfliktní cesty a uvolní starý soukromý soubor až po uložení nové cesty do databáze. Chybějící originály z dosud nerozbalených ZIPů doplní běžná akce Restore.

## Spuštění ve webu

Uživatel s oprávněním staff a přístupem k uploadu může spustit **Reclassify existing observations** z nabídky se třemi tečkami v detailu dokončeného uploadu. Pro zpracování části uploadu vyberte soubory v **Media files** a použijte stejnou akci v nabídce hromadných úprav. Výběr může zahrnovat více stránek jednoho uploadu.

Na detailu uploadu se automaticky obnovuje počet zpracovaných pozorování i počet uložených predikcí. Stránku můžete zavřít. Po dokončení či chybě dostanete oznámení v aplikaci. Úloha používá stávající rámečky a zachová přiřazené taxony i jejich ověření. U videí zatím chybí přesná pozice snímku, proto je úloha vynechá.

Pro každý upload může běžet jedna reklasifikace. Po dvou hodinách bez odezvy lze úlohu spustit znovu. Dokončené dávky zůstávají uložené a opožděné odpovědi nahrazené úlohy se ignorují.

## Diagnostika pro správce

Nejprve zjistěte počet vhodných pozorování v uploadu 123. Bez `--apply` se nekontroluje fyzická dostupnost souborů ani nespouští model.

```sh
python manage.py reclassify_observations 123
python manage.py reclassify_observations 123 --media-id 456 --media-id 789 --apply
python manage.py reclassify_observations 123 --apply
```

Druhý příkaz zpracuje pouze dva vybrané soubory. Třetí zpracuje celý upload. Vstupem je připravený obrázek a uložený výřez každého pozorování. Videa zatím vynecháváme, protože pozorování nemá uloženou pozici snímku ve videu. Vynecháváme také záznamy bez detekce, bez cesty k obrázku nebo bez použitelného rámečku.

Příkaz čeká na výsledky SpeciesNet po dávkách nejvýše 64 pozorování. V pozorování mění jen `predicted_taxon` a `predicted_taxon_confidence`. Stejně jako import může doplnit chybějící údaje v katalogu taxonů. Přiřazený taxon, jeho ověření, identity, rámečky a sekvence zůstávají zachované. Pokud se mezitím změní výřez, cesta k obrázku nebo původní predikce, výsledek se přeskočí. Při selhání dávky zůstávají dokončené dávky uložené.

## Sekvence

Při běžném importu ZIPu se první sekvence vytvoří při registraci médií po uložení lokalit a časů pořízení včetně náhradních časů ze ZIPu. Po potvrzení transakce se spustí klasifikace. Pokud selže, vytvořené sekvence zůstanou v databázi. Výsledky klasifikace nezmění ručně upravené časy, lokality ani přiřazení do sekvencí.

Migrace zapne automatické přepočty i pro starší uploady. Sama žádné sekvence nezmění. U dokončeného uploadu se po přidání přes `append_image`, smazání souboru, uložení změněného času pořízení nebo lokality a odstranění lokality po potvrzení transakce naplánuje přepočet celého dotčeného uploadu. Změny během probíhající archivové klasifikace automatický přepočet nevyvolají.

Ruční spojení nebo rozdělení sekvencí vypne automatické přepočty pro celý dotčený upload. Výslovný přepočet může takové úpravy přepsat. První příkaz přepočítá skupiny jednorázově, druhý je přepočítá a zapne automatiku, třetí automatiku vypne bez změny skupin.

```sh
python manage.py recalculate_sequences 123
python manage.py recalculate_sequences 123 --enable-auto
python manage.py recalculate_sequences 123 --disable-auto
```

Přímé hromadné zápisy přes `QuerySet.update` a `bulk_update` obcházejí signály Django. Po takové změně vstupů zavolejte v téže transakci `schedule_upload_sequences(upload_id)` pro každý dotčený upload. Po změně časového limitu pracovní skupiny nebo výpadku fronty lze použít jednorázový přepočet.

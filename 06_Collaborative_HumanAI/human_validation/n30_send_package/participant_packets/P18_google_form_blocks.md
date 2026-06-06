# Paper 06 Human Validation: P18

For each item, ask the annotator to answer:
- Is the retrieved memory relevant to the query? (Yes/No)
- Confidence in your relevance judgment (1-5)
- Explanation usefulness (1-5)
- Explanation completeness (1-5)
- Explanation understandability (1-5)
- Does the shown evidence support the judgment? (Yes/No)
- Optional free-text comment

## P18 Item 05

Dataset: MS_MARCO
Condition: score_only

Query: what is a furuncle boil

Retrieved memory: A boil, also called a furuncle, is a deep folliculitis, infection of the hair follicle. It is most commonly caused by infection by the bacterium Staphylococcus aureus, resulting in a painful swollen area on the skin caused by an accumulation of pus and dead tissue. Signs and symptoms [edit]. Boils are bumpy, red, pus-filled lumps around a hair follicle that are tender, warm, and very painful. They range from pea-sized to golf ball-sized. A yellow or white point at the center of the lump can be seen when the boil is ready to drain or discharge pus.

Retrieval score: 0.828

## P18 Item 03

Dataset: MS_MARCO
Condition: attention_only

Query: how much do bartenders make

Retrieved memory: According to the Bureau of Labor Statistics, the average hourly wage for a bartender is $10.36, and the average yearly take-home is $21,550. Bartending can be a lot of things. For some it is exciting, for others exhausting. At times there is a lot of fun to be had, at others it is rather dull. But for the most part, bartending is almost always rewarding in the financial sense, as long as you stick with it.

Attention evidence: {"attention_evidence": [{"evidence_token": "according", "weight": 0.42}, {"evidence_token": "bureau", "weight": 0.21}, {"evidence_token": "labor", "weight": 0.14}]}

## P18 Item 18

Dataset: MS_MARCO
Condition: attention_only

Query: why is albumin normally absent in urine

Retrieved memory: Albumin is a protein present in the blood. Proteins are normally absent in urine because the kidney cells generally prevent large molecules including proteins, from being excr … eted. Albumin in your urine may be an early sign of kidney problems although some people have small amounts of albumin in their urine normally.

Attention evidence: {"attention_evidence": [{"evidence_token": "albumin", "weight": 0.42}, {"evidence_token": "normally", "weight": 0.21}, {"evidence_token": "absent", "weight": 0.14}, {"evidence_token": "urine", "weight": 0.105}]}

## P18 Item 14

Dataset: MS_MARCO
Condition: score_only

Query: cost to frame basement

Retrieved memory: 1 A lot depends on how much is included and the quality of the final project. 2 Finishing a basement in a relatively new home can start around $20 -$35 a square foot, or $30,000 -$70,000 for 1,500-2,000 square feet -- but it can cost $100,000 or more to create a fully-finished space.

Retrieval score: 0.424

## P18 Item 13

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: cost to frame basement

Retrieved memory: Our free calculator uses recent, trusted data to estimate costs for your Basement Wall Framing project. For a basic 125 square feet project in zip code 47474, the benchmark cost to Frame Basement Walls ranges between $2.51 - $3.17 per square foot* . To estimate costs for your project:

EHACM explanation: The retrieved memory appears relevant because it overlaps with the query on: basement.
Memory tier: shared
Provenance: MS MARCO validation passage

## P18 Item 29

Dataset: MS_MARCO
Condition: score_only

Query: salary sacrifice super limits

Retrieved memory: In short, for the 2015/2016 year, there are 2 annual concessional contributions caps you need to be aware of when considering before-tax contribution strategies, namely: 1 $30,000 cap for anyone aged 48 or under as at 30 June 2015. 2 $35,000 cap for anyone aged 49 years or over as at 30 June 2015. Each type of super contribution is subject to a contributions cap. A contributions cap sets a limit on the amount of contributions you can make in any one year. This article explains all of the important rules that apply to concessional contributions.

Retrieval score: 0.316

## P18 Item 10

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: what is vitamin a used for

Retrieved memory: Since vitamin A is fat-soluble it is not needed in daily, large quantities. Fat-soluble vitamins are stored in the body in organs such as the liver. Most of the vitamin A that we consume goes to the liver to be stored until it is needed by another part of the body. The vitamin A that we obtain from animal products is called retinoids and can be used by our bodies without any modification. The form of vitamin A found in fruits and vegetables is known as carotenoids. The most common type of carotenoid is-carotene (beta carotene).

EHACM explanation: The memory shares some surface terms (vitamin) but does not provide the requested answer.
Memory tier: global
Provenance: MS MARCO validation passage

## P18 Item 02

Dataset: MS_MARCO
Condition: score_only

Query: walgreens store sales average

Retrieved memory: The average revenue in 2011 of a Starbuck Store was $1,078,000, up from $1,011,000 in 2010. The average ticket (total purchase) at domestic Starbuck stores in No … vember 2007 was reported at $6.36. In 2008, the average ticket was flat (0.0% change).

Retrieval score: 0.334

## P18 Item 15

Dataset: MS_MARCO
Condition: attention_only

Query: erudite divergent definition

Retrieved memory: The smart ones, the ones value knowledge and logic are Erudite. They know everything. . Erudite is one of the five factions in the world of Divergent, the one and only faction dedicated to knowledge, intelligence, curiosity, and astuteness. It was formed by those who blamed ignorance for the war that had occurred in the past, causing them to split into factions in the first place. They also use Dauntless as their soldiers near the end of Divergent. They have a close relationship with Amity, but Amity are not involved in the war because they are the peace faction. No relationship is stated between Erudite and Candor.

Attention evidence: {"attention_evidence": [{"evidence_token": "erudite", "weight": 0.42}]}

## P18 Item 17

Dataset: MS_MARCO
Condition: score_only

Query: why is albumin normally absent in urine

Retrieved memory: Share. Albumin is a protein present in the blood. Proteins are normally absent in urine because the kidney cells generally prevent large molecules including proteins, from being excreted. Some proteins may appear in the urine in normal individuals also if blood levels are very high. In kidney diseases, albumin will appear in the urine even with normal blood levels.

Retrieval score: 0.792

## P18 Item 27

Dataset: MS_MARCO
Condition: attention_only

Query: what is vegetable bouillon

Retrieved memory: Any broth made by cooking meat, poultry, fish, or vegetables in water. The liquid strained off after cooking is bouillon. A bouillon cube is a compressed, flavor-concentrated cube of dehyrated meat, poultry, fish, or vegetable stock. Bouillon granuales are the granular form of the dehydrated concentrate. Plural: B

Attention evidence: {"attention_evidence": [{"evidence_token": "any", "weight": 0.42}, {"evidence_token": "broth", "weight": 0.21}, {"evidence_token": "made", "weight": 0.14}]}

## P18 Item 26

Dataset: MS_MARCO
Condition: score_only

Query: what does a western blot detect

Retrieved memory: Western blot. A western blot is a laboratory method used to detect specific protein molecules from among a mixture of proteins. This mixture can include all of the proteins associated with a particular tissue or cell type. The first step in a western blot is to prepare the protein sample by mixing it with a detergent called sodium dodecyl sulfate, which makes the proteins unfold into linear chains and coats then with a negative charge.

Retrieval score: 0.388

## P18 Item 21

Dataset: MS_MARCO
Condition: attention_only

Query: cost to file bankruptcy in virginia

Retrieved memory: If your creditors or the judge feel or find out that you have not been entirely forthcoming in your bankruptcy filing, it could jeopardize the outcome of your petition. The cost for filing a Chapter 7 bankruptcy is $306. This fee may not be waived but you may be able to pay it in installments. The fee of $281 for a Chapter 13 bankruptcy cannot be waived. Chapter 13 Requirements. If you are filing a Chapter 13 bankruptcy, a proposed repayment plan must also be submitted. Generally, this is the value of all the nonexempt property you own (see Virginia bankruptcy exemptions). 3) All disposable income must be paid into the plan for at least three years (you may use up to five years in order to meet the second test that you pay at least as much as in a Chapter 7).

Attention evidence: {"attention_evidence": [{"evidence_token": "bankruptcy", "weight": 0.42}]}

## P18 Item 07

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: what can urinalysis detect

Retrieved memory: Urinalysis is a test that evaluates a sample of your urine. Urinalysis is used to detect and assess a wide range of disorders, such as urinary tract infection, kidney disease and diabetes. Urinalysis involves examining the appearance, concentration and content of urine. Abnormal urinalysis results may point to a disease or illness. For example, a urinary tract infection can make urine look cloudy instead of clear. Increased levels of protein in urine can be a sign of kidney disease.

EHACM explanation: The retrieved memory appears relevant because it overlaps with the query on: detect, urinalysis.
Memory tier: shared
Provenance: MS MARCO validation passage

## P18 Item 30

Dataset: MS_MARCO
Condition: attention_only

Query: want is tom cruise doing now

Retrieved memory: Right now, Tom Cruise will do anything to repair his image, including attempting to date someone who looks eerily like his ex-wife, Nicole Kidman. According to new reports, Tom is flirting heavily with his Mission Impossible 5 co-star, Rebecca Ferguson.

Attention evidence: {"attention_evidence": [{"evidence_token": "now", "weight": 0.42}, {"evidence_token": "tom", "weight": 0.21}, {"evidence_token": "cruise", "weight": 0.14}]}

## P18 Item 01

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: walgreens store sales average

Retrieved memory: The average Walgreens salary ranges from approximately $15,000 per year for Customer Service Associate / Cashier to $179,900 per year for District Manager. Average Walgreens hourly pay ranges from approximately $7.35 per hour for Laboratory Technician to $68.90 per hour for Pharmacy Manager. Salary information comes from 7,810 data points collected directly from employees, users, and jobs on Indeed.

EHACM explanation: The retrieved memory appears relevant because it overlaps with the query on: average, walgreens.
Memory tier: shared
Provenance: MS MARCO validation passage

## P18 Item 20

Dataset: MS_MARCO
Condition: score_only

Query: where was movie the birds filmed

Retrieved memory: The greatest films The Greatest and the Best in Cinematic History www.filmsite.org. The Birds (1963) Pages: (1) (2) (3) (4) Background The Birds (1963) is a modern Hitchcock thriller/masterpiece, his first film with Universal Studios. It is the apocalyptic story of a northern California coastal town filled with an onslaught of seemingly unexplained, arbitrary and chaotic attacks of ordinary birds-not birds of prey.

Retrieval score: 0.406

## P18 Item 28

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: what is vegetable bouillon

Retrieved memory: It is typically made from dehydrated vegetables, meat stock, a small portion of fat, salt and seasonings, shaped into a small cube. Vegetarian and vegan types are also made. Bouillon is also available in both granular or powdered form. (February 2008). Various bouillon cubes. A bouillon cube /ˈbuːjɒn/ (Canada and US) or stock cube (Australia, Ireland, New Zealand, South Africa, UK) or broth cube (Philippines) is dehydrated bouillon (French for broth) or stock formed into a small cube about 15 mm wide.

EHACM explanation: The memory has little direct evidence for the query and should be treated as a likely non-relevant retrieval.
Memory tier: global
Provenance: MS MARCO validation passage

## P18 Item 24

Dataset: MS_MARCO
Condition: attention_only

Query: what is a hummingbird moth

Retrieved memory: Also called hawk moths, sphinx moths, clearwing moths and bee-hawk moths, and in the caterpillar stage, they are called hornworms. Hummingbird moths share a lot of common characteristics with hummingbirds, which often leads to confusion if backyard birders aren't aware that these distinct moths may be nearby. 1 Flocks: Hummingbirds are more aggressive than moths, and while some flocks may form at feeding areas, it is more common to see hummingbirds alone. 2 Hummingbird moths, however, are more likely to travel together and show no aggression toward other moths.

Attention evidence: {"attention_evidence": [{"evidence_token": "also", "weight": 0.42}, {"evidence_token": "called", "weight": 0.21}, {"evidence_token": "hawk", "weight": 0.14}]}

## P18 Item 06

Dataset: MS_MARCO
Condition: attention_only

Query: what is a furuncle boil

Retrieved memory: Knowledge center. A boil, also known as a furuncle is a skin abscess, a painful bump that forms under the skin-it is full of puss. A carbuncle is collection of boils that develop under the skin. When bacteria infect hair follicles they can swell up and turn into boils.

Attention evidence: {"attention_evidence": [{"evidence_token": "boil", "weight": 0.42}, {"evidence_token": "furuncle", "weight": 0.21}]}

## P18 Item 09

Dataset: MS_MARCO
Condition: attention_only

Query: what is vitamin a used for

Retrieved memory: Vitamin A is also used for shigellosis, diseases of the nervous system, nose infections, loss of sense of smell, asthma, persistent headaches, kidney stones, overactive thyroid, iron-poor blood (anemia), deafness, ringing in the ears, and precancerous mouth sores (leukoplakia). It can also be made in a laboratory. Vitamin A is used for treating vitamin A deficiency. It is also used to reduce complications of diseases such as malaria, HIV, measles, and diarrhea in children with

Attention evidence: {"attention_evidence": [{"evidence_token": "vitamin", "weight": 0.42}, {"evidence_token": "used", "weight": 0.21}]}

## P18 Item 08

Dataset: MS_MARCO
Condition: score_only

Query: what can urinalysis detect

Retrieved memory: Urinalysis: One way to test for bladder cancer is to check for blood in the urine (called hematuria). This can be done during a urinalysis, which is a simple test to check for blood and other substances in the urine.

Retrieval score: 0.316

## P18 Item 11

Dataset: MS_MARCO
Condition: score_only

Query: what causes genetic alterations in normal cells

Retrieved memory: The initiation of cell transformation is generally associated with genetic alterations in normal cells that lead to the loss of intercellular-and/or extracellular-matrix- (ECM-) mediated cell adhesion. Cancer afflicts an organ or a tissue by inducing abnormal and uncontrolled division of cells that either constitute it or migrate to it. At the cellular level, this is caused by genetic alterations in networks that regulate cell division and cell death.

Retrieval score: 0.81

## P18 Item 04

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: how much do bartenders make

Retrieved memory: A bartender’s income is comprised mostly of tips– 55% to be exact. In some states, employers aren’t even required to pay their bartenders the minimum wage and can pay as low as $2.13 per hour, and they depend on their tips almost entirely. Bartending can be a lot of things. For some it is exciting, for others exhausting. At times there is a lot of fun to be had, at others it is rather dull. But for the most part, bartending is almost always rewarding in the financial sense, as long as you stick with it.

EHACM explanation: The memory has little direct evidence for the query and should be treated as a likely non-relevant retrieval.
Memory tier: global
Provenance: MS MARCO validation passage

## P18 Item 12

Dataset: MS_MARCO
Condition: attention_only

Query: what causes genetic alterations in normal cells

Retrieved memory: 1 Fail to stop uncontrolled cell growth. 2 Normal cells know when to stop growing so that you have just the right number of each type of cell. 3 Cancer cells lose the controls (tumor suppressor genes) that tell them when to stop growing. A gene mutation can instruct a healthy cell to: 1 Allow rapid growth. 2 A gene mutation can tell a cell to grow and divide more rapidly. 3 This creates many new cells that all have that same mutation. 4

Attention evidence: {"attention_evidence": [{"evidence_token": "normal", "weight": 0.42}, {"evidence_token": "cells", "weight": 0.21}]}

## P18 Item 23

Dataset: MS_MARCO
Condition: score_only

Query: what is a hummingbird moth

Retrieved memory: Hummingbird Moth. The hummingbird moth is an enchanting insect. Many mistake it for a hummingbird, it is that charming! On summer evenings, my husband and I sit outside in front of our flower garden watching hummingbirds. Also, we have the pleasure of viewing these moths, a creature that resembles a hummingbird in many ways. There are 2 usual suspects that are categorized as hummingbird moths: 1) The Clearwing Moth (Scientic Name-Hemaris thysbe). The Clearwing moth is a beautiful insect

Retrieval score: 0.774

## P18 Item 22

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: cost to file bankruptcy in virginia

Retrieved memory: People in Northern Virginia were hit hard by the 2005 bankruptcy law. That law set a new test for eligibility to file Chapter 7 bankruptcy. Instead of looking to see if you can really afford to pay your debts, the bankruptcy court uses an average budget to decide if you should be forced to pay. People in Northern Virginia and the 2005 Bankruptcy Law. (Stafford, Fairfax, Loudoun, Arlington and Prince William.) That means people in Northern Virginia are at a big disadvantage trying to qualify for Chapter 7 bankruptcy. Here’s the good news: We have nine years of experience helping people in Northern Virginia with

EHACM explanation: The memory shares some surface terms (bankruptcy, file, virginia) but does not provide the requested answer.
Memory tier: global
Provenance: MS MARCO validation passage

## P18 Item 19

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: where was movie the birds filmed

Retrieved memory: The Birds filming location: the Schoolhouse: Bodega Lane, Bodega, Northern California. Alfred Hitchcock ’s film of the Daphne du Maurier short story (originally set in Cornwall, England) uses lots of process (special effects) shots but, as usual, the director plays fair with the geography. The Birds filming location: the restaurant: Tides Wharf and Restaurant, Bodega Bay, Northern California. The Tides Wharf & Restaurant, in which the assorted locals shelter from the bird attacks, has expanded into an unrecognisable hotel complex since the film was made. The big surprise is that there is no town.

EHACM explanation: The retrieved memory appears relevant because it overlaps with the query on: birds.
Memory tier: shared
Provenance: MS MARCO validation passage

## P18 Item 16

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: erudite divergent definition

Retrieved memory: Erudite. Erudite was formed by those who blamed human ignorance for the faults of society. They formed Erudite as a way of eliminating ignorance and darkness from human minds. Their symbol is a single blue eye that most likely represents their knowledge of the world. Erudite’s leader is Jeanine Matthews, proven to be the smartest member of the faction based on her IQ level.

EHACM explanation: The memory shares some surface terms (erudite) but does not provide the requested answer.
Memory tier: global
Provenance: MS MARCO validation passage

## P18 Item 25

Dataset: MS_MARCO
Condition: ehacm_explanation

Query: what does a western blot detect

Retrieved memory: Western blot using an antibody that recognizes proteins modified with lipoic acid. The western blot (sometimes called the protein immunoblot) is a widely used analytical technique used to detect specific proteins in a sample of tissue homogenate or extract. It uses gel electrophoresis to separate native proteins by 3-D structure or denatured proteins by the length of the polypeptide. The name western blot was given to the technique by W. Neal Burnette and is a play on the name Southern blot, a technique for DNA detection developed earlier by Edwin Southern.

EHACM explanation: The retrieved memory appears relevant because it overlaps with the query on: blot, western.
Memory tier: shared
Provenance: MS MARCO validation passage

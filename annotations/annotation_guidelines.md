# Annotation guidelines

Both annotators label the same 200 websites with one main topic each, using the saved text in `annotation_sample.csv`. There are 15 topics and two exception codes.

## Why 15 topics

A first scheme had 26 finer topics, but several appeared only once or twice in 200 sites. That is too few to measure agreement or judge a clustering, so related subjects were merged into 15. For sensitivity checks, `annotation_manifest.json` maps the 26 finer topics to the 15, and the 15 to nine broader ones. The number of topics is not meant to match the number of clusters.

## Labels

| Code | Human-readable label | Include | Exclude / decision boundary |
|---|---|---|---|
| `HEALTH_MEDICAL_THERAPY` | Medical care & therapy | Physicians, medical clinics, diagnostic tests, mental health, rehabilitation, speech therapy, massage/therapeutic care | Beauty salons → `BEAUTY_PERSONAL_CARE`; health news → `MEDIA_INFORMATION`; charitable health association → `PUBLIC_CIVIC_NONPROFIT` if its primary function is advocacy |
| `BEAUTY_PERSONAL_CARE` | Beauty & personal care | Beauticians, barbers, beauty studios, cosmetics, soaps, perfume, skincare and personal-care merchants | Physician-provided diagnostics or surgery → `HEALTH_MEDICAL_THERAPY` |
| `EDUCATION_TRAINING` | Formal education & training | Schools, tutoring, vocational training, educational providers | Sports academies → `SPORTS_OUTDOORS`; a website publishing education news → `MEDIA_INFORMATION` |
| `SPORTS_OUTDOORS` | Sports, fitness & outdoors | Gyms, sports clubs, sailing/hiking instruction, martial arts, sporting/outdoor equipment | Sports journalism → `MEDIA_INFORMATION`; sports medicine → `HEALTH_MEDICAL_THERAPY` |
| `TRAVEL_HOSPITALITY_FOOD` | Travel, accommodation & food | Hotels, vacation accommodation, visitor car rental, restaurants/cafés, grocery/coffee/wine retailers | Wedding/event venue → `ARTS_EVENTS`; car parts/repair → `AUTOMOTIVE_MARINE` |
| `BUILT_ENVIRONMENT` | Construction, building systems & home goods | Construction/renovation, architecture, real-estate development, electrical/plumbing/lift services, home hardware, furniture, building products | Industrial machines not principally for buildings → `INDUSTRY_ENERGY_AGRI`; vehicle services → `AUTOMOTIVE_MARINE` |
| `INDUSTRY_ENERGY_AGRI` | Industry, energy & agriculture | Manufacturing, B2B materials, industrial machinery, recycling, renewables, oil/fuel distribution, agricultural production | Building-specific contractors → `BUILT_ENVIRONMENT`; gasoline fleet card software → examine whether mobility/IT dominates |
| `AUTOMOTIVE_MARINE` | Automotive & marine | Vehicle parts, batteries, auto repair, marine maintenance/boats, fleet fuel administration | Visitor-only car rentals → `TRAVEL_HOSPITALITY_FOOD`; sailing sports club → `SPORTS_OUTDOORS` |
| `TECH_DIGITAL_ELECTRONICS` | Software, IT & office technology | Software, cyber/security, website development, computer repair, electronics and office-system goods | The client industry of software is **not** the software provider's topic; a hotel using software is still hospitality |
| `BUSINESS_FINANCE_FACILITY` | Professional, finance & facility services | Law, accounting, consulting, insurance, HR, B2B administrative/print services, professional cleaning, facility support | Genuine editorial business news → `MEDIA_INFORMATION`; public service operator → `PUBLIC_CIVIC_NONPROFIT` |
| `PUBLIC_CIVIC_NONPROFIT` | Civic & nonprofit organizations | Public utilities, chambers, community groups, charities, scientific/patient associations, public-benefit organizations | A news company publishing civic stories → `MEDIA_INFORMATION` |
| `MEDIA_INFORMATION` | Media, journalism & information | News, magazines, blogs, reference portals, weather sites, thematic reporting | Websites whose primary offering is betting or casino guides → `GAMBLING_BETTING`; music production/event providers → `ARTS_EVENTS` |
| `ARTS_EVENTS` | Arts, creative work & events | Art studios, music studios, event/DJ/venue services, exhibitions, dance arts | Editorial arts journalism → `MEDIA_INFORMATION`; shops selling clothing/gifts → `FASHION_JEWELLERY_GIFTS` |
| `GAMBLING_BETTING` | Gambling, casinos & betting | Casino operators/pages, casino-review affiliates, betting tips, lottery information | Sports clubs → `SPORTS_OUTDOORS`; articles about sports **without** betting focus → `MEDIA_INFORMATION` |
| `FASHION_JEWELLERY_GIFTS` | Fashion, jewellery & gifts | Clothing, leather goods, jewellery, watches, craft gifts, seasonal items and gift shops | Cosmetics → `BEAUTY_PERSONAL_CARE`; home/building goods → `BUILT_ENVIRONMENT` |
| `OTHER` | Other substantive subject | Clear subject not reasonably covered (e.g. pet grooming, escort services) | **Not a coherent topic category**; each such site needs a free-text specific subject |
| `INSUFFICIENT` | Insufficient archived evidence | Parked/for-sale domain, suspended site, blank/demo-only template, ambiguous generic cart | If a clear product/service is stated despite a coming-soon page, assign its substantive topic and low confidence |

## How to label a site

1. Read the page titles and saved text. Do not visit the live site, look at cluster results, or see the other annotator's labels.
2. Ask: *what is the main purpose of this website?* Choose exactly one code.
3. Follow the saved content, not the domain or brand name. A "pizzeria" domain full of casino pages is `GAMBLING_BETTING`.
4. Judge by purpose, not by keywords. Software sold to hotels is `TECH_DIGITAL_ELECTRONICS`, and an online shop is labelled by what it sells.
5. If a site covers several topics, go by its stated core service, then by what dominates the pages, then by the homepage description.
6. Use `OTHER` when the subject is clear but not covered, and name it in the notes. Use `INSUFFICIENT` when the text does not show a subject.
7. Record your confidence: `high` (clear evidence), `medium` (mixed or limited) or `low` (weak).

## Agreement and final labels

1. Keep both original label files unchanged.
2. Compute Cohen's kappa on all 200 sites, including the two exception codes, **before** discussing disagreements.
3. Settle each disagreement using the saved text and the table above, and save the result in `final.csv`.
4. Leave `OTHER` and `INSUFFICIENT` out when scoring clusterings, because they are not coherent topics. Use the same remaining sites for every algorithm.

## Sample and limitation

The 200 sites are the random `annotate` split (seed 3352606), set aside before clustering. Each text holds up to four saved pages and 1,000 words. The topics were refined after looking at these 200 texts, so the label set is not fully independent of the sample. Cluster results were not used to define the topics.
